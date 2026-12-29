import type { Vec } from './layers.ts';

/** Adam: passo adaptativo por peso, com média (m) e variância (v) móveis do gradiente. */
export class Adam {
  private readonly m: Float32Array;
  private readonly v: Float32Array;
  private t = 0;

  constructor(size: number) {
    this.m = new Float32Array(size);
    this.v = new Float32Array(size);
  }

  step(params: Vec, grads: Vec, lr: number): void {
    const b1 = 0.9, b2 = 0.99, eps = 1e-8;
    this.t++;
    const c1 = 1 - b1 ** this.t; // correção de viés das primeiras iterações
    const c2 = 1 - b2 ** this.t;
    for (let i = 0; i < params.length; i++) {
      const g = grads[i];
      this.m[i] = b1 * this.m[i] + (1 - b1) * g;
      this.v[i] = b2 * this.v[i] + (1 - b2) * g * g;
      params[i] -= (lr * (this.m[i] / c1)) / (Math.sqrt(this.v[i] / c2) + eps);
    }
  }
}

/** Limita o tamanho total do gradiente, para um batch atípico não estragar os pesos. */
export function clipGradients(grads: Vec, maxNorm: number): void {
  let sum = 0;
  for (let i = 0; i < grads.length; i++) sum += grads[i] * grads[i];
  const norm = Math.sqrt(sum);
  if (norm > maxNorm) for (let i = 0; i < grads.length; i++) grads[i] *= maxNorm / norm;
}
