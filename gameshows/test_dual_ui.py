import subprocess
from pathlib import Path


def test_dual_review():
    app = Path(__file__).with_name("editor_ui").joinpath("app.js").read_text()
    script = (
        """
        const assert = require('node:assert/strict');
        const elements = {};
        const el = (tag, textContent) => ({tag, textContent, children: [],
          append(...nodes) { this.children.push(...nodes); },
          replaceChildren() { this.children = []; }});
        const $ = id => elements[id] ??= el('div');
        const btn = (textContent, onclick) => ({textContent, onclick});
        const button = label => $('dualEdits').children[0].children.find(b => b.textContent === label);
        const game = '42', pending = false, loading = false, calls = [];
        let timer, result, played, marks = 0, pos = 0;
        const setTimeout = fn => timer = fn, clearTimeout = () => timer = null;
        const play = (...args) => played = args;
        const api = async (...args) => { calls.push(args); return result; };
        const item = () => session.items[pos], row = () => item().row;
        const go = i => { pos = i; $('question').value = row().question.text; renderDual(); };
        const mark = () => { marks++; renderDual(); }, heading = () => {};
        const edit = {field:'question', before:'Кот', after:'Кит', start:2, stop:3};
        let session = {dual:{status:'available'}, items:[null, 7, 1].map(origin =>
          ({origin, row:{question:{text:'«Кот» и котик'}}}))};
        """
        + app[app.index('function datasetOnly()') : app.index('function displayType()')]
        + app[app.index('for (const k of ["topic", "comment", "price", "tag", "round", "question"') : app.index('for (const [key, id] of [')]
        + """
        (async () => {
          for (const text of ['Кот Кот', 'кот', 'Котик', 'Кот-пёс', '_Кот', 'ЁКот'])
            assert.equal(dualReplacement(text, edit), null);
          assert.equal(dualReplacement('Кот', {...edit, after:'Два слова'}), null);
          result = {status:'busy', info:'1/2'};
          await $('dualStart').onclick();
          assert.equal($('dualInfo').textContent, '1/2');
          result = {status:'ready', results:{7:{transcript:'Кит', edits:[edit]}, 1:{edits:[{...edit}]}}};
          await timer();
          assert.equal(timer, null);
          $('dualNext').onclick();
          assert.equal(item().origin, 7);
          button('▶ Слушать').onclick();
          assert.deepEqual(played, [2,3]);
          row().question.text = $('question').value = 'Кот и Кот';
          button('Принять').onclick();
          assert.equal(marks, 0);
          assert.ok(button('Принять').disabled);
          row().question.text = 'Моя правка: «Кот» и котик';
          go(1);
          button('Принять').onclick();
          assert.equal(row().question.text, 'Моя правка: «Кит» и котик');
          $('dualNext').onclick();
          assert.equal(item().origin, 1);
          button('Игнорировать').onclick();
          go(0);
          assert.ok($('dualNext').disabled);
          assert.equal(marks, 1);
          const stale = requestDual('dual-status');
          session = {layout:'dataset', dual:{status:'busy'}};
          await stale;
          pollDual();
          renderDual();
          assert.ok($('dual').hidden);
          assert.equal(session.dual.status, 'busy');
          assert.equal(timer, null);
          assert.deepEqual(calls, [['dual-start',{}], ['dual-status',{}], ['dual-status',{}]]);
        })().catch(e => { console.error(e); process.exitCode = 1; });
        """
    )
    subprocess.run(["node", "-e", script], check=True)
