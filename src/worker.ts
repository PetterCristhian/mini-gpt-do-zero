/**
 * Worker de treino: calcula loss e gradientes da sua parte do batch.
 * Os pesos são compartilhados (somente leitura aqui); os gradientes são próprios de cada worker.
 */
import { parentPort, workerData } from 'node:worker_threads';
import { MiniGPT } from './model.ts';
import type { ModelConfig } from './model.ts';

export type Split = 'train' | 'validation' | 'test';
export interface WorkerSetup {
  config: ModelConfig;
  params: Float32Array;
  grads: Float32Array;
  data: Record<Split, Uint16Array>;
}
/** starts = posição do corpus em que cada janela começa. */
export interface Task { split: Split; starts: number[]; train: boolean }

const { config, params, grads, data } = workerData as WorkerSetup;
const model = new MiniGPT(config, params, grads);

parentPort!.on('message', ({ split, starts, train }: Task) => {
  if (train) grads.fill(0);
  let loss = 0;
  for (const s of starts) {
    // O alvo é a própria sequência deslocada em um token.
    loss += model.loss(data[split].subarray(s, s + config.context), data[split].subarray(s + 1, s + config.context + 1), train);
  }
  parentPort!.postMessage(loss);
});
