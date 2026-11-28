// Motion for the hero scene. Every motion is closed-form (no numerical
// integration), so an object always lands exactly where it was aimed and then
// stays there: chips fly on a ballistic arc, bounce with restitution, wobble
// on their rim and settle flat; cards are dealt on a low arc, slide to a stop
// on the felt, and flip over about their long edge.
import * as THREE from '../../vendor/three/three.module.min.js';

export const GRAVITY = -24; // scene units per second squared (the table is ~10 units long)

const UP = new THREE.Vector3(0, 1, 0);
const Z_AXIS = new THREE.Vector3(0, 0, 1);
const X_AXIS = new THREE.Vector3(1, 0, 0);
const qa = new THREE.Quaternion();
const qb = new THREE.Quaternion();

export const easeInOutCubic = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

// A chip thrown from `from` that comes to rest with its centre at `to`.
export class ChipToss {
  constructor({ body, from, to, start, flight, radius, rand, onLand, yaw0 }) {
    this.body = body;
    this.p0 = from.clone();
    this.p1 = to.clone();
    this.t0 = start;
    this.T = flight;
    this.radius = radius;
    this.onLand = onLand;
    this.landed = false;
    this.done = false;
    const T = flight;
    this.v0 = new THREE.Vector3(
      (to.x - from.x) / T,
      (to.y - from.y - 0.5 * GRAVITY * T * T) / T,
      (to.z - from.z) / T,
    );
    // Tumble about the horizontal axis across the direction of travel. Long
    // throws turn over once; short ones stay nearly flat. Either way the chip
    // arrives tipped by `tilt`, which then decays as a rim wobble.
    const dx = to.x - from.x;
    const dz = to.z - from.z;
    const len = Math.hypot(dx, dz) || 1;
    this.axis = new THREE.Vector3(dz / len, 0, -dx / len);
    const flips = len > 2.6 ? 1 : 0;
    this.tilt = (0.16 + rand() * 0.12) * (rand() > 0.5 ? 1 : -1);
    this.flipAngle = flips * Math.PI * 2;
    this.omega = (this.flipAngle + this.tilt) / T;
    this.yaw0 = yaw0 ?? rand() * Math.PI * 2;
    this.yawSpin = (rand() - 0.5) * 5;
    // Bounce schedule: each hop starts at the speed of the last one times the
    // coefficient of restitution, until the hop is too small to see.
    const restitution = 0.32;
    let v = Math.abs(this.v0.y + GRAVITY * T) * restitution;
    let t = 0;
    this.hops = [];
    while (v > 0.45 && this.hops.length < 3) {
      const dur = (2 * v) / -GRAVITY;
      this.hops.push({ t, v, dur });
      t += dur;
      v *= restitution;
    }
    this.settleAt = Math.max(t, 0.9);
  }

  update(now) {
    const t = now - this.t0;
    if (t < 0) return false;
    const { pos, quat } = this.body;
    let angle;
    let yaw;
    if (t < this.T) {
      pos.copy(this.p0).addScaledVector(this.v0, t);
      pos.y += 0.5 * GRAVITY * t * t;
      angle = this.omega * t;
      yaw = this.yaw0 + this.yawSpin * t;
    } else {
      const u = t - this.T;
      if (!this.landed) { this.landed = true; if (this.onLand) this.onLand(this.p1); }
      if (u >= this.settleAt) {
        pos.copy(this.p1);
        quat.setFromAxisAngle(UP, this.yaw0 + this.yawSpin * this.T + this.yawSpin / 6);
        this.done = true;
        return true;
      }
      pos.copy(this.p1);
      for (const h of this.hops) {
        if (u >= h.t && u < h.t + h.dur) {
          const s = u - h.t;
          pos.y += h.v * s + 0.5 * GRAVITY * s * s;
        }
      }
      // Rim wobble: the tilt dies away, and the tipped chip's lowest rim
      // point stays on the surface, so its centre rides up by r * |sin tilt|.
      const tilt = this.tilt * Math.exp(-5.5 * u) * Math.cos(19 * u);
      pos.y += this.radius * Math.abs(Math.sin(tilt));
      angle = this.flipAngle + tilt;
      yaw = this.yaw0 + this.yawSpin * this.T + (this.yawSpin * (1 - Math.exp(-6 * u))) / 6;
    }
    qa.setFromAxisAngle(this.axis, angle);
    qb.setFromAxisAngle(UP, yaw);
    quat.multiplyQuaternions(qa, qb);
    return false;
  }
}

// A card dealt from `from`: a short ballistic hop, then a slide on the felt
// with constant friction that stops exactly at `to`, spinning down to `yaw`.
export class CardDeal {
  constructor({ body, from, to, yaw, faceDown, start, flight = 0.3, slide = 0.32, spin = 6 }) {
    this.body = body;
    this.p0 = from.clone();
    this.p1 = to.clone();
    this.t0 = start;
    this.T1 = flight;
    this.T2 = slide;
    this.flip = faceDown ? Math.PI : 0;
    this.done = false;
    const dx = to.x - from.x;
    const dz = to.z - from.z;
    const dist = Math.hypot(dx, dz) || 1;
    this.dir = new THREE.Vector3(dx / dist, 0, dz / dist);
    this.speed = dist / (flight + slide / 2); // horizontal speed, kept across the touchdown
    this.vy = (to.y - from.y - 0.5 * GRAVITY * flight * flight) / flight;
    this.spin = spin;
    this.yawEnd = yaw;
    this.yawStart = yaw - spin * (flight + slide / 2);
  }

  update(now) {
    const t = now - this.t0;
    if (t < 0) return false;
    const { pos, quat } = this.body;
    let s;
    let yaw;
    let pitch = 0;
    if (t >= this.T1 + this.T2) {
      pos.copy(this.p1);
      qa.setFromAxisAngle(UP, this.yawEnd);
      qb.setFromAxisAngle(Z_AXIS, this.flip);
      quat.multiplyQuaternions(qa, qb);
      this.done = true;
      return true;
    }
    if (t < this.T1) {
      s = this.speed * t;
      yaw = this.yawStart + this.spin * t;
      pos.y = this.p0.y + this.vy * t + 0.5 * GRAVITY * t * t;
      pitch = 0.08 * Math.sin((Math.PI * t) / this.T1); // slight flutter in the air only
    } else {
      const u = t - this.T1;
      const decel = this.speed / this.T2;
      s = this.speed * this.T1 + this.speed * u - 0.5 * decel * u * u;
      yaw = this.yawStart + this.spin * this.T1 + this.spin * u - (0.5 * this.spin * u * u) / this.T2;
      pos.y = this.p1.y;
    }
    pos.x = this.p0.x + this.dir.x * s;
    pos.z = this.p0.z + this.dir.z * s;
    qa.setFromAxisAngle(UP, yaw);
    qb.setFromAxisAngle(X_AXIS, pitch);
    qa.multiply(qb);
    qb.setFromAxisAngle(Z_AXIS, this.flip);
    quat.multiplyQuaternions(qa, qb);
    return false;
  }
}

// Turns a card over about its long axis. The centre rises so that the low
// edge never dips below the felt, plus a small lift arc, and lands flat.
export class CardFlip {
  constructor({ body, start, yaw, rest, halfWidth, from = Math.PI, to = 0, duration = 0.5, onDone }) {
    this.body = body;
    this.t0 = start;
    this.yaw = yaw;
    this.rest = rest.clone();
    this.halfWidth = halfWidth;
    this.from = from;
    this.to = to;
    this.dur = duration;
    this.onDone = onDone;
    this.done = false;
  }

  update(now) {
    const t = now - this.t0;
    if (t < 0) return false;
    const k = Math.min(1, t / this.dur);
    const phi = this.from + (this.to - this.from) * easeInOutCubic(k);
    const { pos, quat } = this.body;
    pos.copy(this.rest);
    pos.y += this.halfWidth * Math.abs(Math.sin(phi)) + 0.1 * Math.sin(Math.PI * k);
    qa.setFromAxisAngle(UP, this.yaw);
    qb.setFromAxisAngle(Z_AXIS, phi);
    quat.multiplyQuaternions(qa, qb);
    if (k >= 1) {
      pos.copy(this.rest);
      this.done = true;
      if (this.onDone) this.onDone();
      return true;
    }
    return false;
  }
}
