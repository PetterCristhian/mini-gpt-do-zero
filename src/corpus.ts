/**
 * Gera o corpus: registros internos de uma empresa fictícia, um documento por linha.
 * Todo documento cita um assunto (item, compra, tema ou ferramenta) no começo e volta a ele depois.
 * Para acertar essa volta, o modelo depende do contexto: é o que `evaluate.ts` mede.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { createRng } from './random.ts';
import type { Rng } from './random.ts';

type Pair = [problem: string, solution: string];

export const PEOPLE = ['Ana', 'Bruno', 'Carla', 'Diego', 'Elisa', 'Fábio', 'Gabriela', 'Heitor', 'Isabel', 'João', 'Karen', 'Lucas',
  'Marina', 'Nelson', 'Olívia', 'Paulo', 'Renata', 'Sérgio', 'Tatiana', 'Vítor'];
const SECTORS = ['o financeiro', 'o jurídico', 'o marketing', 'a logística', 'o atendimento', 'a engenharia', 'o comercial', 'a auditoria'];
const DAYS = ['na segunda-feira', 'na terça-feira', 'na quarta-feira', 'na quinta-feira', 'na sexta-feira'];
const HOURS = ['às nove horas', 'às dez horas', 'às onze horas', 'às quatorze horas', 'às quinze horas', 'às dezesseis horas'];
const ROOMS = ['azul', 'verde', 'amarela', 'branca'];
const NUMBERS = ['dois', 'três', 'quatro', 'cinco', 'seis', 'oito', 'dez'];

const DEVICES: Record<string, Pair[]> = {
  'o notebook': [['não ligava', 'trocou a fonte'], ['esquentava demais', 'limpou a ventoinha'], ['estava muito lento', 'ampliou a memória']],
  'a impressora': [['manchava o papel', 'trocou o toner'], ['puxava várias folhas', 'ajustou a bandeja'], ['não ligava', 'trocou a fonte']],
  'o projetor': [['mostrava a imagem escura', 'trocou a lâmpada'], ['esquentava demais', 'limpou a ventoinha'], ['não ligava', 'trocou a fonte']],
  'o telefone': [['estava sem som', 'trocou o fone'], ['não completava as chamadas', 'corrigiu o ramal']],
  'o servidor': [['estava muito lento', 'ampliou a memória'], ['reiniciava sozinho', 'substituiu o disco'], ['esquentava demais', 'limpou a ventoinha']],
  'a câmera': [['mostrava a imagem escura', 'limpou a lente'], ['não era reconhecida', 'atualizou o driver']],
  'o leitor de crachá': [['recusava os cartões', 'atualizou o cadastro'], ['não ligava', 'trocou a fonte']],
  'a rede sem fio': [['caía toda hora', 'mudou o canal'], ['estava muito lenta', 'instalou outra antena']],
};
const PURCHASES: Record<string, string[]> = {
  'as cadeiras': ['a sala de reunião', 'a equipe nova'],
  'as mesas': ['a equipe nova', 'o espaço de estudo'],
  'os monitores': ['a equipe nova', 'o painel de controle'],
  'os teclados': ['a equipe nova', 'o laboratório'],
  'as luminárias': ['o espaço de estudo', 'a recepção'],
  'os armários': ['o arquivo', 'o laboratório'],
  'as lousas': ['a sala de reunião', 'o espaço de estudo'],
  'os extintores': ['o arquivo', 'a recepção'],
};
const TOPICS: Record<string, string[]> = {
  'o orçamento anual': ['cortar gastos com viagens', 'rever os contratos antigos'],
  'a migração do sistema': ['fazer a mudança em etapas', 'testar a cópia de segurança antes'],
  'a política de férias': ['avisar as datas com um mês de antecedência', 'publicar um calendário único'],
  'a pesquisa de clima': ['ouvir cada equipe em separado', 'divulgar os resultados para todos'],
  'a segurança dos dados': ['trocar as senhas a cada trimestre', 'limitar o acesso aos arquivos'],
  'o plano de treinamento': ['criar uma trilha para iniciantes', 'gravar todas as aulas'],
  'a troca de fornecedor': ['pedir três propostas', 'rever os contratos antigos'],
  'o lançamento do aplicativo': ['começar com um grupo pequeno', 'corrigir os erros graves antes'],
};
const TOOLS: Record<string, string[]> = {
  'o portal de benefícios': ['pedir o reembolso', 'consultar o plano de saúde'],
  'o sistema de ponto': ['registrar a jornada', 'corrigir um horário errado'],
  'a central de chamados': ['pedir ajuda técnica', 'acompanhar um atendimento'],
  'o painel de indicadores': ['ler os números do mês', 'comparar as metas'],
  'a agenda compartilhada': ['reservar uma sala', 'convidar a equipe'],
  'o repositório de documentos': ['achar os modelos de contrato', 'guardar cada versão'],
};

/** Assuntos sem artigo ("notebook", "cadeiras"...), usados para medir a coerência do texto gerado. */
export const SUBJECTS = [DEVICES, PURCHASES, TOPICS, TOOLS].flatMap((g) => Object.keys(g)).map((s) => s.replace(/^\S+ /, ''));

const cap = (s: string) => s[0].toUpperCase() + s.slice(1);
const de = (s: string) => `d${s}`; // de + o financeiro = do financeiro
const em = (s: string) => `n${s}`; // em + o financeiro = no financeiro
const feminine = (n: string) => (n === 'dois' ? 'duas' : n);

function writeDocument(rng: Rng): string {
  const pick = <T>(list: T[]): T => list[Math.floor(rng() * list.length)];
  const [who, other, third] = [...PEOPLE].map((p) => ({ p, k: rng() })).sort((a, b) => a.k - b.k).map((x) => x.p);
  const sector = pick(SECTORS), day = pick(DAYS);

  switch (Math.floor(rng() * 4)) {
    case 0: {
      const item = pick(Object.keys(DEVICES));
      const [problem, solution] = pick(DEVICES[item]);
      return [
        pick([`${who}, ${de(sector)}, abriu um chamado porque ${item} ${problem}.`, `${cap(item)} ${de(sector)} ${problem}, e ${who} abriu um chamado.`]),
        pick([`${other} analisou o caso e ${solution}.`, `${cap(day)}, ${other} foi até o local e ${solution}.`]),
        pick([`Depois disso, ${item} voltou a funcionar.`, `Com isso, ${item} ficou em ordem e ${who} encerrou o chamado.`]),
      ].join(' ');
    }
    case 1: {
      const items = pick(Object.keys(PURCHASES));
      const n = items.startsWith('as') ? feminine(pick(NUMBERS)) : pick(NUMBERS);
      const bare = items.slice(3);
      return [
        pick([`${who}, ${de(sector)}, pediu a compra de ${n} ${bare} para ${pick(PURCHASES[items])}.`, `${cap(sector)} precisava de ${n} ${bare}, e ${who} fez o pedido.`]),
        pick([`${other} aprovou o pedido ${day}.`, `O pedido foi aprovado por ${other}.`]),
        pick([`${cap(items)} chegaram ${pick(DAYS)} e ${who} conferiu a entrega.`, `Uma semana depois, ${items} foram entregues a ${who}.`]),
      ].join(' ');
    }
    case 2: {
      const topic = pick(Object.keys(TOPICS));
      return [
        pick([`${who} marcou uma reunião sobre ${topic} para ${day.slice(3)}, ${pick(HOURS)}.`, `${cap(day)}, ${who} reuniu a equipe na sala ${pick(ROOMS)} para discutir ${topic}.`]),
        pick([`${other} e ${third} participaram.`, `Também participou ${other}, ${de(sector)}.`]),
        `O grupo decidiu ${pick(TOPICS[topic])}.`,
        pick([`${who} enviou a ata sobre ${topic} no mesmo dia.`, `${other} vai acompanhar ${topic} até o fim do mês.`]),
      ].join(' ');
    }
    default: {
      const tool = pick(Object.keys(TOOLS));
      return [
        pick([`${who} começou a trabalhar ${em(sector)} ${day}.`, `${cap(day)}, ${who} entrou na equipe ${de(sector)}.`]),
        pick([`${other} mostrou como usar ${tool} para ${pick(TOOLS[tool])}.`, `Na primeira semana, ${other} explicou ${tool}.`]),
        pick([`As dúvidas sobre ${tool} devem ser enviadas a ${other}.`, `Agora ${who} já usa ${tool} sem ajuda.`]),
      ].join(' ');
    }
  }
}

/** Documentos únicos, para que nenhum texto do treino se repita na validação ou no teste. */
export function buildCorpus(total: number, seed: number): string[] {
  const rng = createRng(seed);
  const docs = new Set<string>();
  while (docs.size < total) docs.add(writeDocument(rng));
  return [...docs];
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const docs = buildCorpus(7200, 42);
  mkdirSync('dataset', { recursive: true });
  const splits = { train: docs.slice(0, 6000), validation: docs.slice(6000, 6600), test: docs.slice(6600) };
  for (const [name, list] of Object.entries(splits)) {
    writeFileSync(`dataset/${name}.txt`, list.join('\n') + '\n');
    console.log(`dataset/${name}.txt: ${list.length} documentos, ${list.join('').length} caracteres`);
  }
}
