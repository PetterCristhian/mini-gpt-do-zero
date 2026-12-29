/**
 * Camadas do Transformer, com forward e backward escritos à mão.
 * Uma sequência de T tokens com C números cada é um vetor plano: x[t * C + c].
 * Todo backward recebe dL/dsaída, soma dL/dpesos em `g*` e devolve dL/dentrada.
 */
export type Vec = Float32Array | Float64Array;

/** Entrega fatias de um único vetor de pesos (e do vetor de gradientes) para cada camada. */
export class Params {
  readonly w: Vec;
  readonly g: Vec;
  private offset = 0;

  constructor(w: Vec, g: Vec) {
    this.w = w;
    this.g = g;
  }

  take(size: number): [Vec, Vec] {
    const range = [this.offset, (this.offset += size)] as const;
    if (this.offset > this.w.length) throw new Error('Vetor de pesos menor que o modelo');
    return [this.w.subarray(...range), this.g.subarray(...range)];
  }

  buffer(size: number): Vec {
    return this.w instanceof Float64Array ? new Float64Array(size) : new Float32Array(size);
  }
}

/** y = W·x + b, aplicado a cada token separadamente. */
export class Linear {
  readonly w: Vec;
  readonly b: Vec;
  private readonly gw: Vec;
  private readonly gb: Vec;
  private readonly nIn: number;
  private readonly nOut: number;
  private readonly y: Vec;
  private readonly dx: Vec;
  private x!: Vec;

  constructor(p: Params, nIn: number, nOut: number, maxT: number) {
    [this.w, this.gw] = p.take(nIn * nOut);
    [this.b, this.gb] = p.take(nOut);
    this.nIn = nIn;
    this.nOut = nOut;
    this.y = p.buffer(maxT * nOut);
    this.dx = p.buffer(maxT * nIn);
  }

  forward(x: Vec, T: number): Vec {
    const { w, b, y, nIn, nOut } = this;
    this.x = x;
    for (let t = 0; t < T; t++)
      for (let o = 0; o < nOut; o++) y[t * nOut + o] = b[o] + dot(w, o * nIn, x, t * nIn, nIn);
    return y;
  }

  backward(dy: Vec, T: number): Vec {
    const { x, w, gw, gb, dx, nIn, nOut } = this;
    dx.fill(0);
    for (let t = 0; t < T; t++)
      for (let o = 0; o < nOut; o++) {
        const d = dy[t * nOut + o];
        gb[o] += d;
        axpy(gw, o * nIn, d, x, t * nIn, nIn);
        axpy(dx, t * nIn, d, w, o * nIn, nIn);
      }
    return dx;
  }
}

/** Deixa cada token com média 0 e variância 1, e depois aplica ganho e deslocamento treináveis. Estabiliza o treino. */
export class LayerNorm {
  readonly gain: Vec;
  private readonly bias: Vec;
  private readonly gGain: Vec;
  private readonly gBias: Vec;
  private readonly C: number;
  private readonly norm: Vec;
  private readonly inv: Vec;
  private readonly y: Vec;
  private readonly dx: Vec;

  constructor(p: Params, C: number, maxT: number) {
    [this.gain, this.gGain] = p.take(C);
    [this.bias, this.gBias] = p.take(C);
    this.C = C;
    this.norm = p.buffer(maxT * C);
    this.inv = p.buffer(maxT);
    this.y = p.buffer(maxT * C);
    this.dx = p.buffer(maxT * C);
  }

  forward(x: Vec, T: number): Vec {
    const { C, gain, bias, norm, inv, y } = this;
    for (let t = 0, o = 0; t < T; t++, o += C) {
      let mean = 0, variance = 0;
      for (let c = 0; c < C; c++) mean += x[o + c] / C;
      for (let c = 0; c < C; c++) variance += (x[o + c] - mean) ** 2 / C;
      inv[t] = 1 / Math.sqrt(variance + 1e-5);
      for (let c = 0; c < C; c++) {
        norm[o + c] = (x[o + c] - mean) * inv[t];
        y[o + c] = norm[o + c] * gain[c] + bias[c];
      }
    }
    return y;
  }

  backward(dy: Vec, T: number): Vec {
    const { C, gain, gGain, gBias, norm, inv, dx } = this;
    for (let t = 0, o = 0; t < T; t++, o += C) {
      let mean = 0, proj = 0;
      for (let c = 0; c < C; c++) {
        const d = dy[o + c] * gain[c];
        gGain[c] += dy[o + c] * norm[o + c];
        gBias[c] += dy[o + c];
        mean += d / C;
        proj += (d * norm[o + c]) / C;
      }
      for (let c = 0; c < C; c++) dx[o + c] = (dy[o + c] * gain[c] - mean - proj * norm[o + c]) * inv[t];
    }
    return dx;
  }
}

/** Atenção causal com várias cabeças: cada token mistura informação dos tokens anteriores (e dele mesmo). */
export class CausalAttention {
  /** Pesos de atenção: att[(h * maxT + t) * maxT + s] = quanto o token t olha para o token s na cabeça h. */
  readonly att: Vec;
  readonly proj: Linear;
  private readonly query: Linear;
  private readonly key: Linear;
  private readonly value: Linear;
  private readonly C: number;
  private readonly heads: number;
  private readonly maxT: number;
  private readonly y: Vec;
  private readonly dq: Vec;
  private readonly dk: Vec;
  private readonly dv: Vec;
  private q!: Vec;
  private k!: Vec;
  private v!: Vec;

  constructor(p: Params, C: number, heads: number, maxT: number) {
    if (C % heads) throw new Error('A dimensão do embedding precisa ser divisível pelo número de cabeças');
    this.query = new Linear(p, C, C, maxT);
    this.key = new Linear(p, C, C, maxT);
    this.value = new Linear(p, C, C, maxT);
    this.proj = new Linear(p, C, C, maxT);
    this.C = C;
    this.heads = heads;
    this.maxT = maxT;
    this.att = p.buffer(heads * maxT * maxT);
    [this.y, this.dq, this.dk, this.dv] = [0, 1, 2, 3].map(() => p.buffer(maxT * C));
  }

  forward(x: Vec, T: number): Vec {
    const { C, heads, maxT, att, y } = this;
    const q = (this.q = this.query.forward(x, T));
    const k = (this.k = this.key.forward(x, T));
    const v = (this.v = this.value.forward(x, T));
    const size = C / heads, scale = 1 / Math.sqrt(size);
    y.fill(0);
    for (let h = 0; h < heads; h++)
      for (let t = 0; t < T; t++) {
        const row = (h * maxT + t) * maxT, to = t * C + h * size;
        // s só vai até t: o token nunca vê o futuro (máscara causal).
        for (let s = 0; s <= t; s++) att[row + s] = dot(q, to, k, s * C + h * size, size) * scale;
        softmax(att, row, t + 1);
        for (let s = 0; s <= t; s++) {
          const a = att[row + s], from = s * C + h * size;
          for (let i = 0; i < size; i++) y[to + i] += a * v[from + i];
        }
      }
    return this.proj.forward(y, T);
  }

  backward(dOut: Vec, T: number): Vec {
    const { C, heads, maxT, att, q, k, v, dq, dk, dv } = this;
    const dy = this.proj.backward(dOut, T);
    const size = C / heads, scale = 1 / Math.sqrt(size);
    const da = new Float64Array(T);
    dq.fill(0);
    dk.fill(0);
    dv.fill(0);
    for (let h = 0; h < heads; h++)
      for (let t = 0; t < T; t++) {
        const row = (h * maxT + t) * maxT, to = t * C + h * size;
        let mean = 0;
        for (let s = 0; s <= t; s++) {
          da[s] = dot(dy, to, v, s * C + h * size, size);
          mean += att[row + s] * da[s];
        }
        for (let s = 0; s <= t; s++) {
          const a = att[row + s], from = s * C + h * size;
          const dScore = a * (da[s] - mean) * scale; // derivada do softmax
          for (let i = 0; i < size; i++) {
            dv[from + i] += a * dy[to + i];
            dq[to + i] += dScore * k[from + i];
            dk[from + i] += dScore * q[to + i];
          }
        }
      }
    const dx = this.query.backward(dq, T);
    add(dx, this.key.backward(dk, T), T * C);
    add(dx, this.value.backward(dv, T), T * C);
    return dx;
  }
}

/** Duas camadas densas com GELU no meio: processa cada token depois que a atenção juntou o contexto. */
export class FeedForward {
  readonly down: Linear;
  private readonly up: Linear;
  private readonly hidden: number;
  private readonly y: Vec;
  private readonly slope: Vec;

  constructor(p: Params, C: number, maxT: number) {
    this.hidden = 4 * C;
    this.up = new Linear(p, C, this.hidden, maxT);
    this.down = new Linear(p, this.hidden, C, maxT);
    this.y = p.buffer(maxT * this.hidden);
    this.slope = p.buffer(maxT * this.hidden);
  }

  forward(x: Vec, T: number): Vec {
    const { y, slope } = this;
    const u = this.up.forward(x, T);
    const k = Math.sqrt(2 / Math.PI);
    for (let i = 0; i < T * this.hidden; i++) {
      const z = u[i], th = Math.tanh(k * (z + 0.044715 * z ** 3));
      y[i] = 0.5 * z * (1 + th);
      slope[i] = 0.5 * (1 + th) + 0.5 * z * (1 - th * th) * k * (1 + 3 * 0.044715 * z * z);
    }
    return this.down.forward(y, T);
  }

  backward(dOut: Vec, T: number): Vec {
    const d = this.down.backward(dOut, T);
    for (let i = 0; i < T * this.hidden; i++) d[i] *= this.slope[i];
    return this.up.backward(d, T);
  }
}

/** Produto escalar de dois trechos de vetor. Soma de 4 em 4 porque é o laço mais executado do projeto. */
export function dot(a: Vec, ao: number, b: Vec, bo: number, n: number): number {
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
  for (; i + 3 < n; i += 4) {
    s0 += a[ao + i] * b[bo + i];
    s1 += a[ao + i + 1] * b[bo + i + 1];
    s2 += a[ao + i + 2] * b[bo + i + 2];
    s3 += a[ao + i + 3] * b[bo + i + 3];
  }
  for (; i < n; i++) s0 += a[ao + i] * b[bo + i];
  return s0 + s1 + s2 + s3;
}

/** a += k·b em um trecho de n números. Também de 4 em 4: domina o custo do backward. */
export function axpy(a: Vec, ao: number, k: number, b: Vec, bo: number, n: number): void {
  let i = 0;
  for (; i + 3 < n; i += 4) {
    a[ao + i] += k * b[bo + i];
    a[ao + i + 1] += k * b[bo + i + 1];
    a[ao + i + 2] += k * b[bo + i + 2];
    a[ao + i + 3] += k * b[bo + i + 3];
  }
  for (; i < n; i++) a[ao + i] += k * b[bo + i];
}

/** Soma `b` em `a`, no lugar. */
export function add(a: Vec, b: Vec, n: number): void {
  for (let i = 0; i < n; i++) a[i] += b[i];
}

/** Transforma n números em probabilidades, no lugar. Subtrair o máximo evita estouro do exponencial. */
export function softmax(x: Vec, start: number, n: number): void {
  let max = -Infinity, sum = 0;
  for (let i = start; i < start + n; i++) if (x[i] > max) max = x[i];
  for (let i = start; i < start + n; i++) sum += x[i] = Math.exp(x[i] - max);
  for (let i = start; i < start + n; i++) x[i] /= sum;
}
