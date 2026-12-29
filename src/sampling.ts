import { softmax } from './layers.ts';
import type { MiniGPT } from './model.ts';
import type { Rng } from './random.ts';
import { END, UNK } from './tokenizer.ts';
import type { Tokenizer } from './tokenizer.ts';

export interface SamplingOptions {
  /** 0 = sempre o token mais provável; quanto maior, mais variado e mais sujeito a erro. */
  temperature: number;
  /** Só sorteia entre os k tokens mais prováveis. */
  topK: number;
  maxTokens: number;
}

/** Todo texto começa logo depois de um <fim>. O espaço final sai porque os tokens já trazem o espaço na frente. */
export const encodePrompt = (tokenizer: Tokenizer, prompt: string): number[] => [END, ...tokenizer.encode(prompt.trimEnd())];

/** Probabilidade de cada token ser o próximo, do mais para o menos provável. */
export function nextToken(model: MiniGPT, ids: number[], temperature = 1): { id: number; p: number }[] {
  const window = ids.slice(-model.config.context); // o que passou do contexto é esquecido
  model.forward(window);
  const p = Float64Array.from(model.logitsAt(window.length - 1), (z) => z / temperature);
  p[UNK] = -Infinity;
  softmax(p, 0, p.length);
  return Array.from(p, (value, id) => ({ id, p: value })).sort((a, b) => b.p - a.p);
}

/** Decode: prevê um token, acrescenta ao texto e repete, até sair <fim> ou atingir o limite. */
export function generate(model: MiniGPT, tokenizer: Tokenizer, prompt: string, options: SamplingOptions, rng: Rng): string {
  const ids = encodePrompt(tokenizer, prompt);
  const start = ids.length;
  while (ids.length - start < options.maxTokens) {
    const top = nextToken(model, ids, options.temperature || 1).slice(0, options.temperature ? options.topK : 1);
    let r = rng() * top.reduce((sum, c) => sum + c.p, 0);
    const chosen = top.find((c) => (r -= c.p) <= 0) ?? top[0];
    if (chosen.id === END) break;
    ids.push(chosen.id);
  }
  return prompt.trimEnd() + tokenizer.decode(ids.slice(start));
}
