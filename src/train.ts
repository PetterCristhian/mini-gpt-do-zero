import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { Worker } from 'node:worker_threads';
import { Adam, clipGradients } from './adam.ts';
import { MiniGPT, countParams, saveModel } from './model.ts';
import type { ModelConfig } from './model.ts';
import { createRng } from './random.ts';
import { END, Tokenizer } from './tokenizer.ts';
import type { Split, Task, WorkerSetup } from './worker.ts';

const { values: args } = parseArgs({
  options: {
    data: { type: 'string', default: 'dataset' },
    name: { type: 'string', default: 'mini-gpt' },
    steps: { type: 'string', default: '5000' },
    batch: { type: 'string', default: '11' },
    lr: { type: 'string', default: '0.003' },
    vocab: { type: 'string', default: '512' },
    context: { type: 'string', default: '96' },
    dim: { type: 'string', default: '64' },
    heads: { type: 'string', default: '4' },
    layers: { type: 'string', default: '2' },
    /** Desvio padrão dos embeddings no início do treino. */
    'embedding-std': { type: 'string', default: '0.02' },
    limit: { type: 'string', default: '0' },
    /** Janelas começam no início de um documento, como na geração. Bom quando o documento cabe no contexto. */
    align: { type: 'boolean', default: false },
    seed: { type: 'string', default: '42' },
    workers: { type: 'string', default: String(Math.min(8, availableParallelism())) },
  },
});
const steps = Number(args.steps), batch = Number(args.batch), maxLr = Number(args.lr), limit = Number(args.limit);
const rng = createRng(Number(args.seed));

mkdirSync('logs', { recursive: true });
mkdirSync('models', { recursive: true });
const lines: string[] = [];
const log = (text: string) => {
  console.log(text);
  lines.push(text);
  writeFileSync(`logs/${args.name}.log`, lines.join('\n') + '\n');
};

// 1. Dados: um documento por linha. O tokenizador só vê o treino.
const read = (split: Split) => readFileSync(join(args.data, `${split}.txt`), 'utf8').split(/\r?\n/).filter(Boolean);
const trainDocs = limit ? read('train').slice(0, limit) : read('train');
const tokenizer = Tokenizer.train(trainDocs, Number(args.vocab));
const encode = (docs: string[]) => Uint16Array.from([END, ...docs.flatMap((d) => [...tokenizer.encode(d), END])]);
const data = { train: encode(trainDocs), validation: encode(read('validation')), test: encode(read('test')) };

// 2. Modelo
const config: ModelConfig = {
  vocabSize: tokenizer.vocab.length,
  context: Number(args.context),
  dim: Number(args.dim),
  heads: Number(args.heads),
  layers: Number(args.layers),
};
for (const [split, ids] of Object.entries(data))
  if (ids.length < config.context + 2) throw new Error(`${split}.txt tem só ${ids.length} tokens; o contexto pede pelo menos ${config.context + 2}`);
const size = countParams(config);
const shared = () => new Float32Array(new SharedArrayBuffer(size * 4));
const model = new MiniGPT(config, shared(), new Float32Array(size));
model.initialize(rng, Number(args['embedding-std']));

// 3. Workers
const pool = Array.from({ length: Number(args.workers) }, () => {
  const grads = shared();
  const workerData: WorkerSetup = { config, params: model.params as Float32Array, grads, data };
  return { grads, worker: new Worker(new URL('./worker.ts', import.meta.url), { workerData }) };
});

/** Divide as janelas entre os workers e devolve a loss média. */
async function run(split: Split, starts: number[], train: boolean): Promise<number> {
  const losses = await Promise.all(pool.map(({ worker }, w) => new Promise<number>((resolve, reject) => {
    worker.once('error', reject);
    worker.once('message', (loss: number) => {
      worker.off('error', reject);
      resolve(loss);
    });
    worker.postMessage({ split, starts: starts.filter((_, i) => i % pool.length === w), train } satisfies Task);
  })));
  return losses.reduce((a, b) => a + b, 0) / starts.length;
}

/** Percorre o split inteiro em janelas seguidas, sem sortear. */
function evaluate(split: Split): Promise<number> {
  const starts: number[] = [];
  for (let s = 0; s + config.context < data[split].length; s += config.context) starts.push(s);
  return run(split, starts, false);
}

log(`Corpus: ${trainDocs.length} documentos de treino, ${data.train.length} tokens | vocabulário ${config.vocabSize}`);
log(`Modelo: ${size} parâmetros | contexto ${config.context}, dim ${config.dim}, ${config.heads} cabeças, ${config.layers} blocos`);
log(`Treino: ${steps} passos, batch ${batch}, lr ${maxLr}, semente ${args.seed}, ${pool.length} workers`);
log(`Loss de quem chuta ao acaso: ln(${config.vocabSize}) = ${Math.log(config.vocabSize).toFixed(4)}`);

// 4. Loop de treino
const adam = new Adam(size);
const started = Date.now();
const history: { step: number; train: number; validation: number }[] = [];
const best = { step: 0, loss: Infinity, params: new Float32Array(size) };
const every = Math.max(1, Math.round(steps / 15)), warmup = Math.min(100, steps / 10);
let running = 0, count = 0;
const lastStart = data.train.length - config.context - 1;
const origins = args.align ? Array.from(data.train.keys()).filter((i) => data.train[i] === END && i < lastStart) : null;

for (let step = 1; step <= steps; step++) {
  const starts = Array.from({ length: batch }, () => origins ? origins[Math.floor(rng() * origins.length)] : Math.floor(rng() * lastStart));
  running += await run('train', starts, true);
  count++;

  model.grads.fill(0);
  for (const { grads } of pool) for (let i = 0; i < size; i++) model.grads[i] += grads[i] / batch;
  clipGradients(model.grads, 1);
  // A taxa de aprendizado sobe no aquecimento e depois cai em cosseno até 5% do máximo.
  const progress = (step - warmup) / (steps - warmup);
  const lr = step < warmup ? (maxLr * step) / warmup : maxLr * (0.05 + 0.475 * (1 + Math.cos(Math.PI * progress)));
  adam.step(model.params, model.grads, lr);

  if (step === 1 || step % every === 0 || step === steps) {
    const validation = await evaluate('validation');
    const record = { step, train: running / count, validation };
    history.push(record);
    running = count = 0;
    if (validation < best.loss) {
      Object.assign(best, { step, loss: validation });
      best.params.set(model.params);
    }
    log(`passo ${String(step).padStart(5)} | loss treino ${record.train.toFixed(4)} | loss validação ${validation.toFixed(4)} | ${((Date.now() - started) / 1000).toFixed(0)}s`);
  }
}

// 5. Fica com os pesos de menor loss de validação e só então mede o teste.
model.params.set(best.params);
const test = await evaluate('test');
log(`Melhor passo: ${best.step} | validação ${best.loss.toFixed(4)} | teste ${test.toFixed(4)} | perplexidade no teste ${Math.exp(test).toFixed(2)}`);
saveModel(`models/${args.name}.json`, model, tokenizer);
writeFileSync(`logs/${args.name}.json`, JSON.stringify({ config, params: size, args, history, best: { step: best.step, validation: best.loss, test } }, null, 2) + '\n');
log(`Modelo salvo em models/${args.name}.json`);
await Promise.all(pool.map(({ worker }) => worker.terminate()));
