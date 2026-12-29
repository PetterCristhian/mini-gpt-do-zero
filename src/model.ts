import { readFileSync, writeFileSync } from 'node:fs';
import { CausalAttention, FeedForward, LayerNorm, Params, add, axpy, dot } from './layers.ts';
import type { Vec } from './layers.ts';
import { crossEntropy } from './loss.ts';
import { gaussian } from './random.ts';
import type { Rng } from './random.ts';
import { Tokenizer } from './tokenizer.ts';

export interface ModelConfig {
  vocabSize: number;
  /** Quantos tokens o modelo enxerga de uma vez. */
  context: number;
  /** Quantos números representam cada token. */
  dim: number;
  heads: number;
  layers: number;
}

/** Bloco do Transformer: x + atenção(x), depois x + densa(x). A soma preserva o que já se sabia do token. */
class Block {
  readonly attention: CausalAttention;
  readonly ff: FeedForward;
  readonly norm1: LayerNorm;
  readonly norm2: LayerNorm;

  constructor(p: Params, { dim, heads, context }: ModelConfig) {
    this.norm1 = new LayerNorm(p, dim, context);
    this.attention = new CausalAttention(p, dim, heads, context);
    this.norm2 = new LayerNorm(p, dim, context);
    this.ff = new FeedForward(p, dim, context);
  }

  forward(x: Vec, T: number, n: number): void {
    add(x, this.attention.forward(this.norm1.forward(x, T), T), n);
    add(x, this.ff.forward(this.norm2.forward(x, T), T), n);
  }

  backward(d: Vec, T: number, n: number): void {
    add(d, this.norm2.backward(this.ff.backward(d, T), T), n);
    add(d, this.norm1.backward(this.attention.backward(d, T), T), n);
  }
}

export class MiniGPT {
  readonly config: ModelConfig;
  readonly params: Vec;
  readonly grads: Vec;
  readonly blocks: Block[];
  private readonly tokens: Vec;
  private readonly positions: Vec;
  private readonly gTokens: Vec;
  private readonly gPositions: Vec;
  private readonly normOut: LayerNorm;
  private readonly x: Vec;
  private readonly dx: Vec;
  private readonly logits: Vec;
  private out!: Vec;

  constructor(config: ModelConfig, params: Vec = new Float32Array(countParams(config)), grads: Vec = params.slice().fill(0)) {
    const { vocabSize, context, dim, layers } = config;
    this.config = config;
    this.params = params;
    this.grads = grads;
    const p = new Params(params, grads);
    [this.tokens, this.gTokens] = p.take(vocabSize * dim);
    [this.positions, this.gPositions] = p.take(context * dim);
    this.blocks = Array.from({ length: layers }, () => new Block(p, config));
    this.normOut = new LayerNorm(p, dim, context);
    this.x = p.buffer(context * dim);
    this.dx = p.buffer(context * dim);
    this.logits = p.buffer(vocabSize);
  }

  initialize(rng: Rng, embeddingStd = 0.02): void {
    for (let i = 0; i < this.params.length; i++) this.params[i] = 0.02 * gaussian(rng);
    for (let i = 0; i < this.tokens.length; i++) this.tokens[i] *= embeddingStd / 0.02;
    for (const norm of [this.normOut, ...this.blocks.flatMap((b) => [b.norm1, b.norm2])]) norm.gain.fill(1);
    // As saídas somadas ao caminho principal começam menores, para a soma não crescer com o número de blocos.
    const scale = 1 / Math.sqrt(2 * this.blocks.length);
    for (const b of this.blocks) for (const w of [b.attention.proj.w, b.ff.down.w]) for (let i = 0; i < w.length; i++) w[i] *= scale;
  }

  /** ids → embedding + posição → blocos → normalização. Guarda um vetor de contexto por token. */
  forward(ids: ArrayLike<number>): void {
    const { dim, context } = this.config, T = ids.length;
    if (T > context) throw new Error(`Sequência de ${T} tokens; o contexto é de ${context}`);
    for (let t = 0; t < T; t++)
      for (let c = 0; c < dim; c++) this.x[t * dim + c] = this.tokens[ids[t] * dim + c] + this.positions[t * dim + c];
    for (const block of this.blocks) block.forward(this.x, T, T * dim);
    this.out = this.normOut.forward(this.x, T);
  }

  /** Uma nota por token do vocabulário para quem vem depois da posição t. Reusa a tabela de embeddings. */
  logitsAt(t: number): Vec {
    const { vocabSize, dim } = this.config;
    for (let v = 0; v < vocabSize; v++) this.logits[v] = dot(this.tokens, v * dim, this.out, t * dim, dim);
    return this.logits;
  }

  /** Loss média de prever targets[t] a partir de ids[0..t]. Com `train`, acumula também os gradientes. */
  loss(ids: ArrayLike<number>, targets: ArrayLike<number>, train = false): number {
    const { vocabSize, dim } = this.config, T = ids.length;
    this.forward(ids);
    this.dx.fill(0);
    let total = 0;
    for (let t = 0; t < T; t++) {
      const d = this.logitsAt(t);
      total += crossEntropy(d, targets[t]);
      if (!train) continue;
      for (let v = 0; v < vocabSize; v++) {
        const g = d[v] / T;
        axpy(this.gTokens, v * dim, g, this.out, t * dim, dim);
        axpy(this.dx, t * dim, g, this.tokens, v * dim, dim);
      }
    }
    if (train) this.backward(ids);
    return total / T;
  }

  private backward(ids: ArrayLike<number>): void {
    const { dim } = this.config, T = ids.length;
    const d = this.normOut.backward(this.dx, T);
    for (let b = this.blocks.length - 1; b >= 0; b--) this.blocks[b].backward(d, T, T * dim);
    for (let t = 0; t < T; t++)
      for (let c = 0; c < dim; c++) {
        this.gTokens[ids[t] * dim + c] += d[t * dim + c];
        this.gPositions[t * dim + c] += d[t * dim + c];
      }
  }
}

export function countParams({ vocabSize, context, dim, layers }: ModelConfig): number {
  const attention = 4 * (dim * dim + dim), feedForward = 8 * dim * dim + 5 * dim, norms = 4 * dim;
  return (vocabSize + context) * dim + layers * (attention + feedForward + norms) + 2 * dim;
}

/** Tokenizador e pesos vão juntos: um modelo só faz sentido com o vocabulário em que foi treinado. */
export function saveModel(path: string, model: MiniGPT, tokenizer: Tokenizer): void {
  const weights = Buffer.from(Float32Array.from(model.params).buffer).toString('base64');
  writeFileSync(path, JSON.stringify({ config: model.config, vocab: tokenizer.vocab, merges: tokenizer.merges, weights }));
}

export function loadModel(path: string): { model: MiniGPT; tokenizer: Tokenizer } {
  const { config, vocab, merges, weights } = JSON.parse(readFileSync(path, 'utf8'));
  const bytes = Uint8Array.from(Buffer.from(weights, 'base64'));
  return { model: new MiniGPT(config, new Float32Array(bytes.buffer)), tokenizer: new Tokenizer(vocab, merges) };
}
