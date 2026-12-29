/** Mostra por dentro uma única previsão: tokens, para onde cada cabeça olha e os próximos tokens mais prováveis. */
import { parseArgs } from 'node:util';
import { loadModel } from './model.ts';
import { encodePrompt, nextToken } from './sampling.ts';

const { values: args, positionals } = parseArgs({
  allowPositionals: true,
  options: { model: { type: 'string', default: 'models/mini-gpt.json' } },
});
const { model, tokenizer } = loadModel(args.model);
const { context, dim, heads } = model.config;
const ids = encodePrompt(tokenizer, positionals.join(' ')).slice(-context);
const name = (id: number) => `[${tokenizer.vocab[id]}]`;
const percent = (p: number) => `${(100 * p).toFixed(1)}%`;

const next = nextToken(model, ids);
console.log(`1. Tokens (${ids.length}):\n   ${ids.map((id) => `${name(id)}=${id}`).join(' ')}`);
console.log(`\n2. Embedding: cada id vira ${dim} números. Início do vetor de ${name(ids.at(-1)!)}:`);
console.log(`   ${Array.from(model.params.subarray(ids.at(-1)! * dim, ids.at(-1)! * dim + 6), (v) => v.toFixed(3)).join(', ')}, ...`);
console.log(`\n3. Atenção: para onde ${name(ids.at(-1)!)} olha antes de prever o próximo token:`);
model.blocks.forEach(({ attention }, b) => {
  for (let h = 0; h < heads; h++) {
    const row = (h * context + ids.length - 1) * context;
    const top = ids.map((id, s) => ({ id, a: attention.att[row + s] })).sort((x, y) => y.a - x.a).slice(0, 4);
    console.log(`   bloco ${b + 1}, cabeça ${h + 1}: ${top.map(({ id, a }) => `${name(id)} ${percent(a)}`).join('  ')}`);
  }
});
console.log('\n4. Próximo token mais provável:');
for (const { id, p } of next.slice(0, 5)) console.log(`   ${percent(p).padStart(6)}  ${name(id)}`);
