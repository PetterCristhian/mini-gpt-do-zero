import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildCorpus } from '../src/corpus.ts';
import { crossEntropy } from '../src/loss.ts';
import { MiniGPT, countParams } from '../src/model.ts';
import { createRng } from '../src/random.ts';
import { Tokenizer, UNK } from '../src/tokenizer.ts';

const config = { vocabSize: 11, context: 6, dim: 8, heads: 2, layers: 2 };
const tiny = () => {
  const model = new MiniGPT(config, new Float64Array(countParams(config)));
  model.initialize(createRng(1));
  for (let i = 0; i < model.params.length; i++) model.params[i] *= 5; // longe de zero, para exercitar toda a rede
  return model;
};

test('gradiente calculado bate com o gradiente numérico em todos os pesos', () => {
  const model = tiny();
  const ids = [3, 1, 4, 1, 5], targets = [1, 4, 1, 5, 9], eps = 1e-5;
  model.loss(ids, targets, true);
  for (let i = 0; i < model.params.length; i++) {
    const original = model.params[i];
    model.params[i] = original + eps;
    const up = model.loss(ids, targets);
    model.params[i] = original - eps;
    const down = model.loss(ids, targets);
    model.params[i] = original;
    const numeric = (up - down) / (2 * eps);
    assert.ok(Math.abs(numeric - model.grads[i]) < 1e-6, `peso ${i}: ${model.grads[i]} x ${numeric}`);
  }
});

test('atenção é causal: mudar um token futuro não altera as previsões anteriores', () => {
  const model = tiny();
  model.forward([3, 1, 4, 1, 5]);
  const before = [...model.logitsAt(2)];
  model.forward([3, 1, 4, 9, 9]);
  assert.deepEqual([...model.logitsAt(2)], before);
});

test('loss com N classes iguais vale ln(N) e não estoura com logits extremos', () => {
  const logits = new Float64Array(512);
  assert.ok(Math.abs(crossEntropy(logits, 7) - Math.log(512)) < 1e-9);
  assert.ok(Math.abs(logits.reduce((a, b) => a + b, 0)) < 1e-9, 'o gradiente p - y soma zero');
  assert.equal(crossEntropy(Float64Array.of(1000, 0, -1000), 2), 2000);
});

test('tokenizador recompõe o texto e troca caractere desconhecido por <unk>', () => {
  const docs = buildCorpus(200, 1);
  const tokenizer = Tokenizer.train(docs, 300);
  assert.equal(tokenizer.vocab.length, 300);
  for (const doc of buildCorpus(50, 1)) assert.equal(tokenizer.decode(tokenizer.encode(doc)), doc);
  assert.deepEqual(tokenizer.encode('漢'), [UNK]);
});
