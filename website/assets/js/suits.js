// Suit glyphs as SVG path data in a 100 x 100 box. Shared by the hero card
// textures (via Path2D) and mirrored in the inline SVG sprites in the pages.
export const SUIT_PATHS = {
  c: 'M50 4a21 21 0 0 1 17.6 32.5A21 21 0 1 1 55 64q2 22 15 32H30q13-10 15-32a21 21 0 1 1-12.6-27.5A21 21 0 0 1 50 4z',
  d: 'M50 2 88 50 50 98 12 50z',
  h: 'M50 92C22 72 4 56 4 33 4 16 16 6 30 6c9 0 16 5 20 12 4-7 11-12 20-12 14 0 26 10 26 27 0 23-18 39-46 59z',
  s: 'M50 4C60 22 96 38 96 62c0 15-11 24-24 24-8 0-14-4-18-9q2 13 14 19H32q12-6 14-19c-4 5-10 9-18 9C15 86 4 77 4 62 4 38 40 22 50 4z',
};

export const SUIT_NAMES = { c: 'clubs', d: 'diamonds', h: 'hearts', s: 'spades' };
export const RANK_NAMES = {
  2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight', 9: 'Nine',
  T: 'Ten', J: 'Jack', Q: 'Queen', K: 'King', A: 'Ace',
};
export const isRed = (suit) => suit === 'd' || suit === 'h';
