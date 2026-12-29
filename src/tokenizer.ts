/**
 * Tokenizador BPE (Byte Pair Encoding, aqui sobre caracteres).
 * Começa com um token por caractere e junta, repetidas vezes, o par vizinho mais frequente do corpus.
 */
export const UNK = 0; // caractere que não existe no corpus
export const END = 1; // separa documentos: marca o início e o fim de cada texto
const SPECIAL = ['<unk>', '<fim>'];

/** Separa em palavras (com o espaço da frente), números e pontuação. Uma junção nunca atravessa duas palavras. */
const words = (text: string): string[] => text.match(/ ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s/gu) ?? [];

export class Tokenizer {
  readonly vocab: string[];
  readonly merges: [string, string][];
  private readonly ids: Map<string, number>;
  private readonly ranks: Map<string, number>;
  private readonly cache = new Map<string, number[]>();

  constructor(vocab: string[], merges: [string, string][]) {
    this.vocab = vocab;
    this.merges = merges;
    this.ids = new Map(vocab.map((token, id) => [token, id]));
    this.ranks = new Map(merges.map(([a, b], rank) => [`${a}\0${b}`, rank]));
  }

  static train(docs: string[], vocabSize: number): Tokenizer {
    const counts = new Map<string, number>();
    for (const doc of docs) for (const w of words(doc)) counts.set(w, (counts.get(w) ?? 0) + 1);
    const entries = [...counts].map(([word, count]) => ({ parts: [...word], count }));
    const vocab = [...SPECIAL, ...[...new Set(entries.flatMap((e) => e.parts))].sort()];
    const known = new Set(vocab);
    const merges: [string, string][] = [];

    while (vocab.length < vocabSize) {
      const pairs = new Map<string, number>();
      for (const { parts, count } of entries)
        for (let i = 0; i + 1 < parts.length; i++) {
          const key = `${parts[i]}\0${parts[i + 1]}`;
          pairs.set(key, (pairs.get(key) ?? 0) + count);
        }
      let best = '', bestCount = 1;
      for (const [key, count] of pairs) if (count > bestCount) [best, bestCount] = [key, count];
      if (!best) break; // nenhum par se repete
      const [a, b] = best.split('\0');
      merges.push([a, b]);
      if (!known.has(a + b)) vocab.push(a + b);
      known.add(a + b);
      for (const e of entries) e.parts = join(e.parts, a, b);
    }
    return new Tokenizer(vocab, merges);
  }

  encode(text: string): number[] {
    return words(text).flatMap((word) => {
      let ids = this.cache.get(word);
      if (!ids) this.cache.set(word, (ids = this.encodeWord(word)));
      return ids;
    });
  }

  /** Aplica as junções na mesma ordem em que foram aprendidas. */
  private encodeWord(word: string): number[] {
    let parts = [...word];
    for (;;) {
      let rank = Infinity;
      for (let i = 0; i + 1 < parts.length; i++) rank = Math.min(rank, this.ranks.get(`${parts[i]}\0${parts[i + 1]}`) ?? Infinity);
      if (rank === Infinity) return parts.map((p) => this.ids.get(p) ?? UNK);
      parts = join(parts, ...this.merges[rank]);
    }
  }

  decode(ids: ArrayLike<number>): string {
    return Array.from(ids, (id) => this.vocab[id]).join('');
  }
}

function join(parts: string[], a: string, b: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < parts.length; i++) {
    if (parts[i] === a && parts[i + 1] === b) {
      out.push(a + b);
      i++;
    } else out.push(parts[i]);
  }
  return out;
}
