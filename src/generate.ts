/** Continua um texto: npm run generate -- "O notebook". Sem texto, abre um modo interativo. */
import { createInterface } from 'node:readline/promises';
import { parseArgs } from 'node:util';
import { loadModel } from './model.ts';
import { createRng } from './random.ts';
import { generate } from './sampling.ts';

const { values: args, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    model: { type: 'string', default: 'models/mini-gpt.json' },
    temperature: { type: 'string', default: '0.8' },
    'top-k': { type: 'string', default: '40' },
    tokens: { type: 'string', default: '120' },
    samples: { type: 'string', default: '1' },
    seed: { type: 'string' },
  },
});
const { model, tokenizer } = loadModel(args.model);
const rng = createRng(args.seed ? Number(args.seed) : Date.now());
const options = { temperature: Number(args.temperature), topK: Number(args['top-k']), maxTokens: Number(args.tokens) };

const show = (prompt: string) => {
  for (let i = 0; i < Number(args.samples); i++) console.log(generate(model, tokenizer, prompt, options, rng) + '\n');
};

if (positionals.length) show(positionals.join(' '));
else {
  const terminal = createInterface({ input: process.stdin, output: process.stdout });
  console.log('Digite o começo de um texto e tecle Enter. Linha vazia gera um texto livre; Ctrl+C sai.');
  terminal.setPrompt('> ');
  terminal.prompt();
  for await (const line of terminal) {
    show(line);
    terminal.prompt();
  }
}
