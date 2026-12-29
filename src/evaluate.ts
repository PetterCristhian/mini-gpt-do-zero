/** Mede o que a loss não mostra: o texto gerado é coerente? É novo ou foi decorado? */
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { PEOPLE, SUBJECTS } from './corpus.ts';
import { loadModel } from './model.ts';
import { createRng } from './random.ts';
import { encodePrompt, generate, nextToken } from './sampling.ts';
import { END } from './tokenizer.ts';

const { values: args } = parseArgs({
  options: {
    name: { type: 'string', default: 'mini-gpt' },
    samples: { type: 'string', default: '500' },
    temperature: { type: 'string', default: '0.8' },
    /** Documentos de treino usados pelo modelo (o mesmo --limit do treino). */
    limit: { type: 'string', default: '0' },
  },
});
const { model, tokenizer } = loadModel(`models/${args.name}.json`);
const read = (split: string) => readFileSync(`dataset/${split}.txt`, 'utf8').split(/\r?\n/).filter(Boolean);
const train = read('train').slice(0, Number(args.limit) || undefined), test = read('test');
const sentences = (doc: string) => doc.split(/(?<=\.) /);

const patterns = SUBJECTS.map((s) => new RegExp(`(?<!\\p{L})${s}(?!\\p{L})`, 'giu'));
/** Coerente = cita um único assunto, pelo menos duas vezes, e termina em ponto. */
const coherent = (doc: string) => {
  const counts = patterns.map((p) => doc.match(p)?.length ?? 0).filter(Boolean);
  return counts.length === 1 && counts[0] >= 2 && doc.endsWith('.');
};
/** Nos textos reais de teste em que o último nome já tinha aparecido: o modelo põe o nome certo em primeiro lugar? */
function nameCopy(): string {
  const names = new RegExp(PEOPLE.join('|'), 'g');
  let hits = 0, probability = 0, total = 0;
  for (const doc of test) {
    const found = [...doc.matchAll(names)], last = found.at(-1);
    if (!last || !found.slice(0, -1).some((m) => m[0] === last[0])) continue;
    const next = nextToken(model, encodePrompt(tokenizer, doc.slice(0, last.index)));
    const [id] = tokenizer.encode(` ${last[0]}`);
    if (next[0].id === id) hits++;
    probability += next.find((c) => c.id === id)!.p;
    total++;
  }
  const pct = (x: number) => `${((100 * x) / total).toFixed(1)}%`;
  return `acerta ${pct(hits)}, probabilidade média ${pct(probability)} (acaso: ${(100 / PEOPLE.length).toFixed(1)}%, ${total} casos)`;
}
const percent = (docs: string[], ok: (d: string) => boolean) => `${((100 * docs.filter(ok).length) / docs.length).toFixed(1)}%`;

const rng = createRng(7);
const options = { temperature: Number(args.temperature), topK: 40, maxTokens: 150 };
const texts = Array.from({ length: Number(args.samples) }, () => generate(model, tokenizer, '', options, rng));
const seenDocs = new Set(train), seenSentences = new Set(train.flatMap(sentences));

// Referência sem atenção: prevê só pelo token anterior, contando pares no treino (com suavização).
const V = tokenizer.vocab.length, pairs = new Float64Array(V * V).fill(0.01), totals = new Float64Array(V).fill(0.01 * V);
const walk = (docs: string[], visit: (a: number, b: number) => void) => {
  let previous = END;
  for (const id of docs.flatMap((d) => [...tokenizer.encode(d), END])) {
    visit(previous, id);
    previous = id;
  }
};
walk(train, (a, b) => { pairs[a * V + b]++; totals[a]++; });
let bigram = 0, n = 0;
walk(test, (a, b) => { bigram -= Math.log(pairs[a * V + b] / totals[a]); n++; });

const report = [
  `Modelo: ${args.name} | ${texts.length} textos gerados sem prompt, temperatura ${args.temperature}`,
  `Loss no teste prevendo só pelo token anterior (bigrama): ${(bigram / n).toFixed(4)}`,
  `Coerentes (um único assunto, retomado depois): ${percent(texts, coherent)} | nos textos reais de teste: ${percent(test, coherent)}`,
  `Repetir um nome já citado, nos textos de teste: ${nameCopy()}`,
  `Textos que não existem no treino: ${percent(texts, (d) => !seenDocs.has(d))}`,
  `Frases que não existem no treino: ${percent(texts.flatMap(sentences), (s) => !seenSentences.has(s))}`,
  '', 'Primeiros textos gerados:', ...texts.slice(0, 5).map((t) => `- ${t}`),
].join('\n');
console.log(report);
writeFileSync(`logs/${args.name}-avaliacao.txt`, report + '\n');
