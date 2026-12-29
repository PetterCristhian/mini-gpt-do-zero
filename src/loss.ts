import type { Vec } from './layers.ts';

/**
 * Entropia cruzada com N classes (N = tamanho do vocabulário; a classe certa é o próximo token).
 * L = -log(softmax(z)[alvo]) = log(Σ e^z) - z[alvo], calculada a partir dos logits para nunca chegar em log(0).
 * Substitui `logits` pelo gradiente dL/dz = p - y, com y = 1 no alvo e 0 no resto.
 */
export function crossEntropy(logits: Vec, target: number): number {
  let max = -Infinity, sum = 0;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - max);
  const loss = Math.log(sum) + max - logits[target];
  for (let i = 0; i < logits.length; i++) logits[i] = Math.exp(logits[i] - max) / sum;
  logits[target] -= 1;
  return loss;
}
