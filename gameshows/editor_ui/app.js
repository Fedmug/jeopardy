"use strict";
const $ = (id) => document.getElementById(id),
  video = document.querySelector("video"),
  main = document.querySelector("main");
const el = (tag, text, cls) => {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
const btn = (label, fn) => {
  const b = el("button", label);
  b.onclick = fn;
  return b;
};
let game,
  session,
  jobs = [],
  pos = 0,
  dirty = 0,
  saved = 0,
  saving = null,
  timer,
  until,
  tab = "voice",
  crop,
  drag,
  loading = false,
  pending = false;
const item = () => session.items[pos],
  row = () => item().row;
const time = (t) => new Date(Math.round(t * 1000)).toISOString().slice(14, 22);
function notice(msg = "") {
  $("error").hidden = !msg;
  $("error").textContent = msg;
}
function status(msg) {
  $("status").textContent = msg;
  $("status").title = msg;
}
async function api(action, data = {}, g = game) {
  const response = await fetch("/api/" + g + "/" + action, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Editor": "1" },
    body: JSON.stringify(data),
  });
  if (!response.headers.get("content-type")?.includes("application/json"))
    throw Error(`Сервер вернул неожиданный ответ (HTTP ${response.status}, ${action}). Проверьте журнал редактора.`);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "Ошибка сохранения");
  return result;
}
function fail(e) {
  notice(e.message);
  if (saved !== dirty) status("Не сохранено · Ctrl + S для повтора");
}
window.onunhandledrejection = (e) => fail(e.reason);
function mark(reset = true) {
  if (reset) item().checked = false;
  dirty++;
  status("Сохраняю…");
  list();
  checkButton();
  clearTimeout(timer);
  timer = setTimeout(() => save().catch(fail), 500);
}
async function save() {
  clearTimeout(timer);
  if (saving) return saving;
  saving = (async () => {
    while (saved !== dirty) {
      const version = dirty;
      const res = await api("save", {
        revision: session.revision,
        items: session.items,
      });
      session.revision = res.revision;
      showSyncPending(true);
      saved = version;
      notice();
      status("✓ Сохранено");
    }
  })();
  try {
    await saving;
  } finally {
    saving = null;
  }
}
window.onbeforeunload = (e) => {
  if (dirty !== saved || pending) {
    e.preventDefault();
    e.returnValue = true;
  }
};
function checkButton() {
  $("done").textContent = item().checked ? "Снять ✓" : "✓ Далее";
  $("done").title = item().checked
    ? "Снять отметку проверки · Ctrl + Enter"
    : "Отметить проверенным и перейти к следующему непроверенному · Ctrl + Enter";
  $("prev").disabled = pos === 0;
  $("next").disabled = pos === session.items.length - 1;
  $("down").disabled = $("next").disabled;
  $("up").disabled = $("prev").disabled;
  $("remove").disabled = session.items.length === 1;
  $("insertBefore").title = `Вставить вопрос перед № ${pos + 1}`;
  $("add").title = `Вставить вопрос после № ${pos + 1}`;
  $("remove").title = `Удалить вопрос № ${pos + 1}`;
}
function recognitionWarnings(it) {
  return session.evidence?.[it.origin - 1]?.warnings || [];
}
function list() {
  renderDual();
  const warnings = recognitionWarnings(item());
  $("recognition").hidden = !warnings.length;
  $("recognition").textContent = (item().checked ? "Проверено · " : "Проверить · ") + warnings.join(" · ");
  const items = session.items,
    count = items.filter((it) => it.checked).length;
  $("count").textContent = count + " / " + items.length;
  $("progress").max = items.length;
  $("progress").value = count;
  const filter = $("filter").value,
    needle = $("search").value.trim().toLowerCase();
  const nav = $("list");
  nav.replaceChildren();
  let last;
  items.forEach((it, i) => {
    const r = it.row,
      ref = session.automatic[it.origin - 1];
    if (
      (filter === "todo" && it.checked) ||
      (filter === "risk" && !recognitionWarnings(it).length) ||
      (filter === "unreliable" && r.is_reliable !== false) ||
      (filter === "unclassified" && r.topics?.length) ||
      (filter === "empty" && r.answer.text) ||
      (filter === "media" && !r.question.content && !r.answer.content) ||
      (filter === "changed" && JSON.stringify(r) === JSON.stringify(ref))
    )
      return;
    if (
      needle &&
      String(i + 1) !== needle &&
      ![r.topic, r.question.text, r.answer.text, r.comment, ...(r.topics || []).flatMap(t => [t.topic, t.subtopic])]
        .join(" ")
        .toLowerCase()
        .includes(needle)
    )
      return;
    if (last !== r.round) {
      last = r.round;
      nav.append(el("small", last === "final" ? "Финал" : "Раунд " + last));
    }
    const b = btn("", () => go(i));
    const problems = recognitionWarnings(it);
    b.classList.toggle("risk", !it.checked && problems.length > 0);
    const special = r.round !== "final" && (r.tag === "cat" || r.tag === "auction");
    const type = special ? $("tag").querySelector(`option[value="${r.tag}"]`).textContent : "";
    b.title = [type, r.topic, r.price || "—", ...problems].filter(Boolean).join(" · ");
    b.append(
      el("b", (it.checked ? "✓" : "") + (i + 1)),
      el("span", r.topic || "Без темы"),
    );
    if (special) {
      const badge = el("span", r.tag === "cat" ? "Кот" : type, "question-type " + r.tag);
      badge.setAttribute("aria-label", type);
      b.append(badge);
    }
    b.classList.toggle("current", i === pos);
    b.classList.toggle("ok", it.checked);
    nav.append(b);
  });
  if (!nav.children.length) nav.append(el("small", "Нет вопросов по фильтру"));
}
$("search").oninput = list;
$("filter").onchange = list;
function sourceLink(name, folder = "assets") {
  return "/media/" + game + "/" + folder + "/" + encodeURIComponent(name);
}
function img(name, folder) {
  const n = el("img");
  n.src = sourceLink(name, folder) + "?v=" + session.revision;
  n.alt = name;
  n.onclick = () => {
    $("large").alt = n.alt;
    $("large").src = n.src;
    $("photoViewer").showModal();
  };
  return n;
}
$("close").onclick = () => $("photoViewer").close();
function audio(name, folder) {
  const a = el("audio");
  a.controls = true;
  a.preload = "metadata";
  a.src = sourceLink(name, folder);
  a.onplay = () => {
    video.pause();
    document.querySelectorAll("audio").forEach((n) => {
      if (n !== a) n.pause();
    });
  };
  return a;
}
const analyses = new WeakMap();
function dialoguePanel(box, source) {
  const current = item(), result = analyses.get(current) || source || {};
  const w = result.window, suggestion = result.suggestion;
  const section = el("details");
  section.open = true;
  section.append(el("summary", "Разбор диалога"));
  const initial = session.initial[current.origin - 1];
  const manual = initial && current.voiceEnd !== initial.voiceEnd;
  const normal = current.row.round !== "final" && !["cat", "auction"].includes(current.row.tag);
  const end = normal && (manual ? current.voiceEnd : source?.readingCue?.end);
  const confirmed = end > current.start && end < current.stop;
  const from = confirmed ? end : w?.aligned && w.start === current.start && w.stop === current.stop
    ? w.dialogue.start : current.voiceEnd;
  section.append(btn("▶ Диалог", () => play(from < current.stop && from >= current.start ? from : current.start,
    w?.selection && w.stop === current.stop && w.dialogue.stop > from ? w.dialogue.stop : current.stop)));
  for (const mode of ["B", "C"]) {
    const button = btn(mode === "B" ? "Разобрать заново" : "Сначала решить", async () => {
      const input = {start: current.start, stop: current.stop, row: current.row, mode};
      if (confirmed) input.voice = [Math.max(current.start, current.voiceStart), end];
      const before = JSON.stringify(input);
      button.disabled = true;
      const label = button.textContent;
      button.textContent = "Анализ…";
      try {
        const output = await api("analyse", input);
        if (before !== JSON.stringify({...input,start:current.start,stop:current.stop,row:current.row}))
          throw Error("Вопрос изменён. Повторите анализ.");
        analyses.set(current, output);
        if (item() === current) auto();
      } finally {
        button.disabled = false;
        button.textContent = label;
      }
    });
    section.append(button);
  }
  if (w) {
    const all = el("details");
    all.append(el("summary", "Полный фрагмент"), el("p", [w.full, w.selection?.text].filter(Boolean).join(" ")));
    section.append(all, el("p", w.dialogue.text));
    if (w.turns?.length) {
      const roles = el("details");
      roles.append(el("summary", "Кто говорит · по голосу"));
      for (const t of w.turns) roles.append(btn(`▶ ${t.speaker} · ${t.text}`,
        () => play(Math.max(current.start,t.start-.3),Math.min(current.stop,t.stop+.4))));
      section.append(roles);
    }
    if (w.selection) section.append(el("small", "Следующий выбор · " + w.selection.text));
  }
  if (suggestion) {
    const s = suggestion;
    if (s.hypotheses.length) section.append(el("small", "Гипотезы · " + s.hypotheses.join(", ")));
    for (const warning of s.doubts) section.append(el("p", "⚠ " + warning));
    for (const e of s.evidence)
      section.append(btn("▶ " + time(e.start) + " · " + e.role + (e.speaker ? " · " + e.speaker : "") + " · " + e.quote,
        () => play(Math.max(current.start,e.start-.3),Math.min(current.stop,e.stop+1))));
    for (const [label,key,value] of [
      ["Ответ","answer",s.answer],["Комментарий","comment",s.comment],
      ["Попытки","players_answers",s.players_answers.map(a => (a.correct ? "✓ " : "✗ ") + a.answer).join(" · ")]
    ]) {
      if (!value) continue;
      section.append(el("p",label + " · " + value),btn("Взять · " + label, () => {
        if (key === "players_answers") {
          row().players_answers = structuredClone(s.players_answers);
          syncAnswer();
          players();
        } else {
          if (key === "answer") row().answer.text = value;
          else row().comment = value;
          $(key).value = value;
        }
        mark();
      }));
    }
  }
  box.append(section);
}
function auto() {
  const r = session.automatic[item().origin - 1],
    d = session.evidence[item().origin - 1],
    box = $("auto");
  box.replaceChildren();
  dialoguePanel(box, d);
  if (!r) {
    box.append(el("p", "Вопрос добавлен вручную"));
    return;
  }
  box.append(el("small", [r.topic, r.price].filter(Boolean).join(" · ")));
  for (const [k, label] of [
    ["question", "Вопрос"],
    ["answer", "Ответ"],
  ]) {
    box.append(el("p", label + " · " + (r[k].text || "Не распознан")));
    for (const name of r[k].content || [])
      box.append(
        name.endsWith(".mp3")
          ? audio(name, "automatic")
          : img(name, "automatic"),
      );
  }
  for (const a of r.players_answers || [])
    box.append(el("p", (a.correct ? "✓ " : "✗ ") + a.answer));
  if (d.hints.length)
    box.append(el("small", "Словарь · " + d.hints.join(", ")));
  const details = el("details");
  details.open = true;
  details.append(
    el("summary", "Речь и диалог"),
    el("p", d.reading),
    el("p", d.dialogue),
  );
  box.append(details);
  for (const [method, text] of Object.entries(d.alternatives || {})) {
    const alt = el("details");
    alt.append(
      el("summary", method),
      el("p", text),
      btn("Взять текст вопроса", () => {
        row().question.text = text;
        $("question").value = text;
        mark();
      }),
    );
    box.append(alt);
  }
}
// Track only text copied in this tab. Never overwrite a manually edited answer.
const copiedAnswers = new WeakMap();
function syncAnswer() {
  const r = row();
  const current = r.answer.text || "";
  if (current.trim() && copiedAnswers.get(r) !== current) return;
  const winners = new Set((r.players_answers || [])
    .filter(a => a.correct && /[\p{L}\p{N}]/u.test(a.answer))
    .map(a => a.answer.trim()));
  const answer = winners.size === 1 ? [...winners][0] : "";
  r.answer.text = $("answer").value = answer;
  copiedAnswers.set(r, answer);
}
function players() {
  const box = $("players");
  box.replaceChildren();
  const arr = row().players_answers || [];
  arr.forEach((a, i) => {
    const group = el("div"),
      input = el("input"),
      sel = el("select");
    input.placeholder = "Ответ игрока";
    input.value = a.answer;
    input.oninput = () => {
      a.answer = input.value;
      syncAnswer();
      mark();
    };
    sel.add(new Option("Верно", "yes"));
    sel.add(new Option("Неверно", "no"));
    sel.className = sel.value = a.correct ? "yes" : "no";
    sel.onchange = () => {
      sel.className = sel.value;
      a.correct = sel.value === "yes";
      syncAnswer();
      mark();
    };
    group.append(input, sel);
    if (i)
      group.append(
        btn("↑", () => {
          [arr[i - 1], arr[i]] = [arr[i], arr[i - 1]];
          players();
          mark();
        }),
      );
    group.append(
      btn("×", () => {
        arr.splice(i, 1);
        if (!arr.length) delete row().players_answers;
        syncAnswer();
        players();
        mark();
      }),
    );
    box.append(group);
  });
}
$("attempt").onclick = () => {
  const attempts = (row().players_answers ??= []);
  attempts.push({ answer: "", correct: attempts.length === 0 });
  players();
  mark();
  $("players").lastChild.firstChild.focus();
};
function subjectOptions() {
  return Object.keys(session.taxonomy).map(name => new Option(name, name));
}
function subjects() {
  const record = row();
  $("reliable").checked = record.is_reliable !== false;
  $("saveSubjects").hidden = !session.inDataset;
  $("addSubject").replaceChildren(new Option("＋ Добавить область знаний", ""), ...subjectOptions());
  const box = $("subjects");
  box.replaceChildren();
  const entries = record.topics || [];
  entries.forEach((entry, index) => {
    const line = el("div", null, "subject");
    const domain = el("select");
    domain.setAttribute("aria-label", index ? "Дополнительная тема" : "Основная тема");
    domain.replaceChildren(...subjectOptions());
    domain.value = entry.topic;
    domain.onchange = () => {
      entry.topic = domain.value;
      delete entry.subtopic;
      subjects();
      mark(false);
    };
    const options = el("datalist");
    options.id = "subtopics-" + index;
    const names = new Set(session.taxonomy[entry.topic]);
    for (const it of session.items)
      for (const other of it.row.topics || [])
        if (other.topic === entry.topic && other.subtopic) names.add(other.subtopic);
    options.replaceChildren(...Array.from(names, name => new Option(name, name)));
    const sub = el("input");
    sub.placeholder = "Подтема (необязательно)";
    sub.setAttribute("aria-label", "Подтема " + (index + 1));
    sub.setAttribute("list", options.id);
    sub.value = entry.subtopic || "";
    sub.oninput = () => {
      if (sub.value.trim()) entry.subtopic = sub.value.trim();
      else delete entry.subtopic;
      mark(false);
    };
    const up = btn("↑", () => {
      [entries[index - 1], entries[index]] = [entry, entries[index - 1]];
      subjects();
      mark(false);
    });
    up.disabled = !index;
    up.title = "Переместить тему выше";
    const remove = btn("×", () => {
      entries.splice(index, 1);
      if (!entries.length) delete record.topics;
      subjects();
      mark(false);
    });
    remove.title = "Убрать тему";
    line.append(domain, sub, options, up, remove);
    box.append(line);
  });
}
$("addSubject").onchange = () => {
  const topic = $("addSubject").value;
  if (!topic) return;
  (row().topics ??= []).push({topic});
  subjects();
  mark(false);
  $("subjects").lastChild.querySelector("input").focus();
};
$("reliable").onchange = () => {
  row().is_reliable = $("reliable").checked;
  mark(false);
};
$("saveSubjects").onclick = async () => {
  if (pending || loading || !confirm("Обновить только смысловые темы и достоверность вопроса № " +
      (pos + 1) + " в dataset_ru/" + game + "?")) return;
  setPending(true);
  try {
    await save();
    const result = await api("classify", {revision: session.revision, index: pos + 1, datasetVersion: session.datasetVersion});
    session.datasetVersion = result.datasetVersion;
    showSyncPending(true);
    notice();
    status("✓ Разметка записана в датасет");
  } catch (e) { fail(e); }
  finally { setPending(false); }
};
function media() {
  const q = row().question,
    voice = $("voicePlayer");
  voice.replaceChildren();
  if (q.voice) {
    const div = el("div", null, "file");
    div.append(
      el("small", "Чтение"),
      audio(q.voice),
      btn("×", () => {
        delete q.voice;
        media();
        mark();
      }),
    );
    voice.append(div);
  }
  for (const k of ["question", "answer"]) {
    const box = $(k + "Media"),
      target = k === "question" ? "answer" : "question",
      part = row()[k];
    box.replaceChildren();
    (part.content || []).forEach((name, i) => {
      const div = el("div", null, "file");
      const remove = () => {
        part.content.splice(i, 1);
        if (!part.content.length) delete part.content;
        media();
        mark();
      };
      div.append(name.endsWith(".mp3") ? audio(name) : img(name));
      div.append(
        btn(target === "answer" ? "К ответу" : "К вопросу", () => {
          (row()[target].content ??= []).push(name);
          remove();
        }),
      );
      if (i)
        div.append(
          btn("↑", () => {
            const a = part.content;
            [a[i - 1], a[i]] = [a[i], a[i - 1]];
            media();
            mark();
          }),
        );
      div.append(btn("×", remove));
      box.append(div);
    });
  }
}
function datasetOnly() { return session?.layout === "dataset"; }

let dualTimer;
const ignoredDual = new Set();
const acceptedDual = new WeakSet();
function dualKey(it, edit) {
  return JSON.stringify([game, it.origin, edit.field, edit.before, edit.after, edit.start, edit.stop]);
}
function dualResult(it) {
  if (it.origin && session.dual?.status === "ready") return session.dual.results[it.origin];
}
function dualEdits(it) {
  return (dualResult(it)?.edits || []).filter(edit => {
    const text = it.row[edit.field]?.text || "";
    return !acceptedDual.has(edit) && !ignoredDual.has(dualKey(it, edit)) &&
      text.includes(edit.before);
  });
}
function dualReplacement(text, {before, after}) {
  const word = /[\p{L}\p{N}\p{M}_]+(?:[-‐‑'’][\p{L}\p{N}\p{M}_]+)*/gu;
  const single = value => /^[\p{L}\p{N}]/u.test(value) && value.match(word)?.[0] === value;
  if (!single(before) || !single(after) || before === after) return null;
  let index = -1;
  for (const match of text.matchAll(word)) {
    if (match[0] !== before) continue;
    if (index !== -1) return null;
    index = match.index;
  }
  return index < 0 ? null : text.slice(0, index) + after + text.slice(index + before.length);
}
function renderDual() {
  const dual = session.dual;
  $("dual").hidden = datasetOnly() || !dual;
  if ($("dual").hidden) return;
  const ready = dual.status === "ready", current = item();
  $("dualStart").hidden = ready || dual.status === "busy";
  $("dualStart").textContent = dual.status === "error" ? "Повторить сверку" : "Запустить сверку";
  $("dualInfo").textContent = dual.info || (dual.status === "busy" ? "Идёт сверка…" : "");
  $("dualNext").hidden = !ready;
  $("dualEdits").replaceChildren();
  const transcript = dualResult(current)?.transcript;
  $("dualText").hidden = !transcript;
  $("dualTranscript").textContent = transcript || "";
  if (!ready) return;
  const edits = dualEdits(current);
  const remaining = session.items.reduce((n, it) => n + dualEdits(it).length, 0);
  $("dualInfo").textContent = `Осталось: ${remaining}`;
  $("dualNext").disabled = remaining === edits.length;
  if (!edits.length) $("dualEdits").append(el("small", dualResult(current)
    ? "Нет оставшихся расхождений" : "Для этого вопроса нет сверки"));
  for (const edit of edits) {
    const {field, before, after, start, stop} = edit;
    const line = el("div", null, "row"), input = $(field);
    const listen = btn("▶ Слушать", () => play(start, stop));
    listen.disabled = session.hasVideo === false;
    const accept = btn("Принять", () => {
      if (pending || loading || item() !== current || !dualEdits(current).includes(edit)) return;
      const text = dualReplacement(input.value, edit);
      if (text === null || input.value !== row()[field].text) return renderDual();
      acceptedDual.add(edit);
      input.value = text;
      input.oninput();
    });
    accept.disabled = dualReplacement(input.value, edit) === null;
    const ignore = btn("Игнорировать", () => {
      ignoredDual.add(dualKey(current, edit));
      renderDual();
    });
    line.append(el("small", field === "question" ? "Вопрос" : "Ответ"),
      el("strong", `${before} → ${after}`), listen, accept, ignore);
    if (edit.archive) line.append(el("small", "Есть в архиве"));
    if (accept.disabled) line.append(el("small", "Нужно одно точное совпадение слова с учётом регистра"));
    $("dualEdits").append(line);
  }
}
$("dualNext").onclick = () => {
  for (let step = 1; step < session.items.length; step++) {
    const i = (pos + step) % session.items.length;
    if (dualEdits(session.items[i]).length) return go(i);
  }
};
function pollDual() {
  clearTimeout(dualTimer);
  if (!datasetOnly() && session?.dual?.status === "busy")
    dualTimer = setTimeout(() => requestDual("dual-status"), 3000);
}
async function requestDual(action) {
  const current = session;
  if (datasetOnly() || !current?.dual) return;
  if (action === "dual-start") {
    current.dual = {status: "busy", info: "Запускаю сверку…"};
    renderDual();
  }
  try {
    const dual = await api(action, {});
    if (session !== current) return;
    current.dual = dual;
  } catch (error) {
    if (session !== current) return;
    current.dual = {status: action === "dual-status" ? "busy" : "error", info: error.message};
  }
  renderDual();
  pollDual();
}
$("dualStart").onclick = () => requestDual("dual-start");
function displayType() {
  const final = row().round === "final";
  $("tag").disabled = final;
  $("tag").value = final ? "final" : row().tag || "";
}
function heading() {
  $("context").textContent =
    (row().round === "final" ? "Финал" : "Раунд " + row().round) +
    " · " +
    (datasetOnly() ? "Из датасета · без таймкодов" : time(item().start) + " — " + time(item().stop));
  $("title").textContent =
    "№ " +
    (pos + 1) +
    " · " +
    (row().topic || "Без темы") +
    (row().price ? " за " + row().price : "");
  $("title").title = $("title").textContent;
}
function go(i) {
  if (loading || pending || i < 0 || i >= session.items.length) return;
  pos = i;
  if (!datasetOnly()) switchPosition = null;
  localStorage.setItem("si-pos-" + game, i);
  until = null;
  video.pause();
  if (video.readyState && !datasetOnly()) video.currentTime = item().start;
  $("dualText").open = false;
  $("raw").open = false;
  $("raw").hidden = datasetOnly();
  $("extra").open = false;
  $("restore").disabled = !item().origin;
  for (const k of ["topic", "comment", "price", "tag", "round"])
    $(k).value = row()[k] ?? "";
  for (const k of ["question", "answer"]) $(k).value = row()[k].text || "";
  $("startTime").value = item().start;
  $("endTime").value = item().stop;
  $("topics").replaceChildren(
    ...Array.from(
      new Set(session.items.map((t) => t.row.topic).filter(Boolean)),
      (s) => new Option(s, s),
    ),
  );
  displayType();
  heading();
  subjects();
  players();
  media();
  if (!datasetOnly()) auto();
  checkButton();
  list();
  if (!datasetOnly()) selectTab("voice");
  const b = document.querySelector("nav .current");
  if (b) b.scrollIntoView({ block: "nearest" });
  window.scrollTo(0, 0);
}
for (const k of ["topic", "comment", "price", "tag", "round", "question", "answer"]) {
  $(k).oninput = () => {
    const v = $(k).value;
    if (k === "answer") copiedAnswers.delete(row());
    if (k === "question" || k === "answer") row()[k].text = v;
    else if (!v) delete row()[k];
    else
      row()[k] =
        k === "price" || (k === "round" && v !== "final") ? Number(v) : v;
    if (k === "round") {
      if (v === "final") delete row().tag;
      displayType();
    }
    heading();
    mark();
  };
}
for (const [key, id] of [
  ["start", "startTime"],
  ["stop", "endTime"],
]) {
  $(id).onchange = () => {
    item()[key] = Number($(id).value);
    mark();
    heading();
  };
  $(key === "start" ? "setStart" : "setEnd").onclick = () => {
    $(id).value = video.currentTime.toFixed(2);
    $(id).onchange();
  };
}
$("prev").onclick = () => go(pos - 1);
$("next").onclick = () => go(pos + 1);
$("done").onclick = async () => {
  if (loading || pending) return;
  const current = item(),
    idx = pos,
    check = !current.checked;
  if (check && !current.row.answer.text?.trim()) syncAnswer();
  current.checked = check;
  mark(false);
  setPending(true);
  try {
    await save();
  } catch (e) {
    current.checked = false;
    mark(false);
    clearTimeout(timer);
    fail(e);
    return;
  } finally {
    setPending(false);
  }
  if (check && current.checked) {
    let next = session.items.findIndex((it, i) => i > idx && !it.checked);
    if (next < 0) next = session.items.findIndex((it) => !it.checked);
    if (next >= 0) go(next);
    else status("Всё проверено · можно выгружать");
  }
};
function reorder(i) {
  session.items.forEach((x, j) => (x.row.index = j + 1));
  go(i);
  mark(false);
}
function insertQuestion(index) {
  if (pending || loading) return;
  const start = datasetOnly() ? null : Number(video.currentTime.toFixed(2));
  if (!datasetOnly() && start >= session.duration) {
    notice("Перемотайте видео к началу пропущенного вопроса.");
    return;
  }
  session.items.splice(index, 0, {
    origin: null,
    checked: false,
    start,
    stop: datasetOnly() ? null : Math.min(session.duration, start + 25),
    voiceStart: start,
    voiceEnd: datasetOnly() ? null : Math.min(session.duration, start + 10),
    row: {
      round: row().round,
      topic: row().topic || "",
      air_date: session.day,
      question: {text: ""},
      answer: {text: ""},
    },
  });
  $("search").value = "";
  $("filter").value = "all";
  reorder(index);
  $("topic").select();
}
$("insertBefore").onclick = () => insertQuestion(pos);
$("add").onclick = () => insertQuestion(pos + 1);
$("remove").onclick = () => {
  if (pending || loading || session.items.length === 1) return;
  if (!confirm(`Удалить из рабочей версии ${$("title").textContent}?\nОстальные вопросы будут перенумерованы.`)) return;
  session.items.splice(pos, 1);
  reorder(Math.min(pos, session.items.length - 1));
};
for (const [id, step] of [
  ["up", -1],
  ["down", 1],
])
  $(id).onclick = () => {
    if (pending) return;
    const arr = session.items;
    [arr[pos], arr[pos + step]] = [arr[pos + step], arr[pos]];
    reorder(pos + step);
  };
$("restore").onclick = () => {
  if (
    item().origin &&
    confirm("Вернуть исходную разметку и вложения этого вопроса?")
  ) {
    session.items[pos] = structuredClone(session.initial[item().origin - 1]);
    mark();
    go(pos);
  }
};
function selectTab(name) {
  tab = name;
  document
    .querySelectorAll("[data-tab]")
    .forEach((n) => n.classList.toggle("active", n.dataset.tab === name));
  $("shot").hidden = name !== "frame";
  $("cut").hidden = name === "frame";
  $("record").textContent =
    name === "voice" ? "Обновить MP3" : "Добавить аудио";
  $("soundRole").hidden = name !== "sound";
  const cue = session.evidence[item().origin - 1]?.readingCue;
  const available = name === "voice" && cue && cue.end > item().voiceStart &&
    cue.end > item().start && cue.end < item().stop && !["cat", "auction"].includes(row().tag)
    && row().round !== "final";
  $("readingCue").hidden = !available;
  if (available) {
    $("cueInfo").textContent = (cue.speaker ? "Смена голоса · " : "") +
      (cue.pause ? "Пауза " + cue.pause.toFixed(2) + " с" : "По времени слов") +
      (cue.click != null ? " · возможный щелчок" : "") + " · конец " + cue.end.toFixed(2) + " с";
    $("listenCue").onclick = () => play(Math.max(item().start, cue.end - 2.5),
      cue.speaker ? Math.min(item().stop, cue.end + 2) : cue.end);
    $("useCue").onclick = () => { $("to").value = cue.end.toFixed(2); };
  }
  if (name === "voice") {
    $("from").value = item().voiceStart.toFixed(2);
    $("to").value = item().voiceEnd.toFixed(2);
  }
  if (name === "sound") {
    $("from").value = video.currentTime.toFixed(2);
    $("to").value = Math.min(session.duration, video.currentTime + 5).toFixed(
      2,
    );
  }
  if (name === "frame") video.pause();
  drawCrop();
}
document
  .querySelectorAll("[data-tab]")
  .forEach((n) => (n.onclick = () => selectTab(n.dataset.tab)));
$("markFrom").onclick = () => ($("from").value = video.currentTime.toFixed(2));
$("markTo").onclick = () => ($("to").value = video.currentTime.toFixed(2));
const sourceLabels = {
  local: "Локальная запись", external: "Внешний диск",
  cache: "Локальный кеш", server: "Поток с сервера",
};
let downloadTimer, switchPosition = null;
function downloadInfo(state) {
  if (!state.active) return state.error || "";
  if (state.percent == null) return "Подготовка загрузки…";
  if (state.percent === 100) return "Проверка и подготовка видео…";
  return `Скачивание — ${state.percent}%`;
}
function showPlayback(state) {
  clearTimeout(downloadTimer);
  $("videoSource").hidden = !state;
  if (!state) return;
  const label = $("sourceLabel"), button = $("downloadVideo");
  const server = state.source === "server";
  label.dataset.source = state.source;
  label.textContent = sourceLabels[state.source];
  button.hidden = !server || state.active;
  button.disabled = false;
  button.textContent = state.error ? "Повторить загрузку" : "Скачать видео локально";
  $("downloadInfo").textContent = downloadInfo(state);
  if (state.active) downloadTimer = setTimeout(() => refreshPlayback("video-status"), 1500);
}
function useLocalVideo() {
  if (loading || !video.paused || !session?.localReady) return;
  switchPosition = video.readyState ? video.currentTime : null;
  showPlayback(session.localReady);
  delete session.localReady;
  video.src = `/video/${game}?local=1`;
}
video.addEventListener("pause", useLocalVideo);
async function refreshPlayback(action) {
  const current = session;
  $("downloadVideo").disabled = true;
  try {
    const state = await api(action);
    if (session !== current) return;
    if (state.source !== "server") {
      current.localReady = state;
      $("downloadInfo").textContent = "Копия готова · переключение на паузе";
      useLocalVideo();
    } else showPlayback(state);
  } catch (error) {
    if (session === current) showPlayback({source: "server", error: error.message});
  }
}
$("downloadVideo").onclick = () => refreshPlayback("video-download");
video.onloadedmetadata = () => {
  if (switchPosition !== null) {
    video.currentTime = switchPosition;
    switchPosition = null;
  } else if (session && !datasetOnly()) video.currentTime = item().start;
  video.playbackRate = Number($("speed").value);
};
video.onerror = () =>
  notice(
    "Браузер не открыл видео. Проверьте поддержку H.264 и AAC и доступ к записи.",
  );
video.onplay = () => {
  document.querySelectorAll("audio").forEach((a) => a.pause());
  monitor();
};
function monitor() {
  if (video.paused) return;
  if (until !== null && video.currentTime >= until) {
    video.pause();
    until = null;
    return;
  }
  requestAnimationFrame(monitor);
}
video.ontimeupdate = () => ($("time").textContent = time(video.currentTime));
$("speed").onchange = () => (video.playbackRate = Number($("speed").value));
function play(start, end) {
  if (end <= start) throw Error("Конец должен быть позже начала");
  until = end;
  video.currentTime = start;
  return video.play();
}
$("play").onclick = () => play(item().start, item().stop);
$("preview").onclick = () =>
  play(Number($("from").value), Number($("to").value));
for (const [id, d] of [
  ["back", -2],
  ["forward", 2],
  ["stepBack", -0.04],
  ["step", 0.04],
]) {
  $(id).onclick = () => {
    video.pause();
    until = null;
    video.currentTime = Math.max(0, video.currentTime + d);
  };
}
function drawCrop() {
  const mode = $("crop").value;
  $("overlay").hidden = tab !== "frame" || mode === "full" || mode === "trim";
  $("overlay").style.pointerEvents = mode === "manual" ? "auto" : "none";
  crop =
    mode === "full" || mode === "trim"
      ? [0, 0, 1, 1]
      : mode === "manual"
        ? [0.1, 0.1, 0.8, 0.8]
        : session.layout === "ntv22"
          ? [172 / 1280, 90 / 720, 939 / 1280, 531 / 720]
          : [70 / 1280, 46 / 720, 1140 / 1280, 628 / 720];
  showRect();
}
function showRect() {
  ["left", "top", "width", "height"].forEach(
    (k, i) => ($("rect").style[k] = crop[i] * 100 + "%"),
  );
}
$("crop").onchange = drawCrop;
function point(e) {
  const r = $("overlay").getBoundingClientRect();
  return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height].map(
    (n) => Math.max(0, Math.min(1, n)),
  );
}
$("overlay").onpointerdown = (e) => {
  video.pause();
  drag = point(e);
  $("overlay").setPointerCapture(e.pointerId);
};
$("overlay").onpointermove = (e) => {
  if (!drag) return;
  const [x, y] = point(e),
    [a, b] = drag;
  crop = [Math.min(a, x), Math.min(b, y), Math.abs(a - x), Math.abs(b - y)];
  showRect();
};
$("overlay").onpointerup = $("overlay").onpointercancel = () => (drag = null);
function setPending(value) {
  pending = value;
  updateQuickFrame();
}
function updateQuickFrame() {
  $("quickFrame").disabled = !session || loading || pending || !video.paused ||
    video.seeking || video.error || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
    video.currentTime >= video.duration;
}
for (const event of ["play", "pause", "seeking", "seeked", "loadeddata", "canplay", "emptied", "error", "ended"]) {
  video.addEventListener(event, updateQuickFrame);
}
$("quickFrame").onclick = () => {
  updateQuickFrame();
  if (!$("quickFrame").disabled) return capture("frame", "question", {crop: [0, 0, 1, 1], autoCrop: true});
};
async function capture(kind, side, frame = {crop, autoCrop: $("crop").value === "trim"}) {
  if (pending || loading) return;
  video.pause();
  const target = item(),
    start = kind === "frame" ? video.currentTime : Number($("from").value),
    end = Number($("to").value);
  setPending(true);
  status("Извлекаю фрагмент…");
  try {
    const { name } = await api("capture", { kind, start, end, ...frame });
    if (kind === "voice") {
      target.voiceStart = start;
      target.voiceEnd = end;
      target.row.question.voice = name;
    } else (target.row[side].content ??= []).push(name);
    media();
    if (kind === "voice") auto();
    mark();
    await save();
  } catch (e) {
    status("Фрагмент не добавлен");
    fail(e);
  } finally {
    setPending(false);
  }
}
$("record").onclick = () => capture(tab, $("soundRole").value);
document
  .querySelectorAll("[data-shot]")
  .forEach((b) => (b.onclick = () => capture("frame", b.dataset.shot)));
async function finish(publish) {
  if (pending || !session) return;
  const first = session.items.findIndex((it) => !it.checked);
  if (first >= 0) {
    go(first);
    notice("Проверьте все вопросы. Открыт первый непроверенный.");
    return;
  }
  const prompt = session.inDataset
    ? "Обновить выпуск в dataset_ru/" + game + " вместе с вложениями? Предыдущая версия сохранится в резервной копии."
    : "Записать проверенную игру в dataset_ru/" + game + "?";
  if (publish && !confirm(prompt)) return;
  setPending(true);
  main.inert = true;
  try {
    await save();
    const data = await api("export", {
      revision: session.revision, publish, datasetVersion: session.datasetVersion,
    });
    if (publish) {
      session.datasetVersion = data.datasetVersion;
      session.inDataset = true;
      jobs.find(j => j.game === game).dataset = true;
      $("saveSubjects").hidden = false;
    }
    showSyncPending(true, data.syncRunning);
    alert("Сохранено в " + data.path +
      (publish ? (data.syncRunning ? "\nСинхронизация запущена в фоне." : "\nВыпуск в очереди синхронизации.") : "") +
      (data.backup ? "\nПредыдущая версия в " + data.backup : "") +
      (data.issues.length ? "\nЗамечания проверки\n" +
        data.issues.map(x => "№ " + x.index + " · " + x.issue).join("\n") : ""));
  } catch (e) { fail(e); }
  finally {
    setPending(false);
    main.inert = false;
  }
}
$("export").onclick = () => finish(false);
$("publish").onclick = () => finish(true);
$("cancel").onclick = () => $("changes").close();
$("format").onclick = async () => {
  if (!session || loading || pending) return;
  setPending(true);
  video.pause();
  const version = dirty;
  try {
    const { rows, previews = {} } = await api("format", { items: session.items });
    if (version !== dirty) throw Error("Текст изменился, повторите проверку");
    const box = $("suggestions"), edits = [], frames = [];
    box.replaceChildren();
    rows.forEach((r, i) => {
      const original = session.items[i].row;
      function offer(label, target, key, value) {
        if (target[key] === value) return;
        const line = el("label"), check = el("input");
        check.type = "checkbox";
        check.checked = true;
        line.append(check, el("strong", "№ " + (i + 1) + " · " + label),
          el("del", target[key]), el("ins", value));
        box.append(line);
        edits.push(() => { if (check.checked) target[key] = value; });
      }
      for (const side of ["question", "answer"]) {
        const content = original[side].content || [];
        content.forEach((name, index) => {
          if (!previews[name]) return;
          const line = el("label"), check = el("input"), image = el("img");
          check.type = "checkbox";
          image.src = "data:image/jpeg;base64," + previews[name];
          image.alt = "Кадр после обрезки";
          const role = side === "question" ? "вопрос" : "ответ";
          line.append(check, el("strong", `№ ${i + 1} · Обрезать кадр (${role})`), el("br"), image);
          box.append(line);
          frames.push({check, name, content, index});
        });
      }
      offer("Тема", original, "topic", r.topic);
      offer("Вопрос", original.question, "text", r.question.text);
      offer("Ответ", original.answer, "text", r.answer.text);
      offer("Комментарий", original, "comment", r.comment);
      r.players_answers?.forEach((a, j) =>
        offer("Ответ игрока", original.players_answers[j], "answer", a.answer));
    });
    if (!edits.length && !frames.length) return notice("Оформление проверено, изменений нет");
    $("apply").onclick = async () => {
      $("changes").close();
      if (!box.querySelector("input:checked")) return;
      const selected = frames.filter(f => f.check.checked);
      setPending(true);
      main.inert = true;
      try {
        if (selected.length) {
          const names = selected.map(f => f.name);
          const replacements = await api("crop-frames", {names});
          if (names.some(name => !replacements[name])) throw Error("Кадры изменились, повторите проверку");
          for (const f of selected) f.content[f.index] = replacements[f.name];
        }
        edits.forEach(apply => apply());
        mark(false);
      } catch (error) {
        fail(error);
        return;
      } finally {
        main.inert = false;
        setPending(false);
      }
      go(pos);
    };
    $("changes").showModal();
  } catch (error) {
    fail(error);
  } finally {
    setPending(false);
  }
};
document.onkeydown = (e) => {
  if (!session || main.hidden || loading || pending || $("changes").open || $("photoViewer").open) return;
  if ((e.ctrlKey || e.metaKey) && e.code === "KeyK") {
    const field = e.target;
    if (!field.matches("textarea, #topic, #players input")) return;
    e.preventDefault();
    const { selectionStart: a, selectionEnd: b } = field;
    field.setRangeText("«" + field.value.slice(a, b) + "»", a, b, "end");
    if (a === b) field.setSelectionRange(a + 1, a + 1);
    field.dispatchEvent(new Event("input"));
  }
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    $("done").click();
  }
  if ((e.ctrlKey || e.metaKey) && e.code === "KeyS") {
    e.preventDefault();
    save().catch(fail);
  }
  if (e.altKey && ["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    go(pos + (e.key === "ArrowLeft" ? -1 : 1));
  }
};
function gameLabel(j) {
  const kind = j.dataset ? "текст" : j.lookup || {
    new:"видео", busy:"обработка", failed:"ошибка", ready:"разметка", missing:"поиск видео",
  }[j.status];
  return "№ " + j.game + " · " + j.day.split("-").reverse().join(".") + " · " + kind +
    (j.syncRunning ? " · Sync…" : j.syncPending ? " · Sync wait" : "");
}
const syncChecks = new Map();
function showSyncPending(value, running, g = game, retryDelay = null) {
  const job = jobs.find(j => j.game === g);
  if (!job) return;
  running ??= job.syncRunning ?? false;
  job.syncPending = value;
  job.syncRunning = running;
  if (g === game) {
    $("syncPending").hidden = !value && !running;
    $("syncPending").textContent = running ? "Sync…" : "Sync wait";
    $("syncPending").title = running ? "Идёт синхронизация выпуска" : "Выпуск ожидает синхронизации";
  }
  const option = Array.from($("game").options).find(o => o.value === g);
  if (option) option.text = gameLabel(job);
  clearTimeout(syncChecks.get(g));
  syncChecks.delete(g);
  if (!running && retryDelay === null) return;
  const check = setTimeout(async () => {
    try {
      const result = await api("sync-status", {}, g);
      if (syncChecks.get(g) === check) showSyncPending(result.syncPending, result.syncRunning, g);
    } catch {
      if (syncChecks.get(g) === check)
        showSyncPending(true, false, g, location.port === "18765" ? 10000 : null);
    }
  }, retryDelay ?? 2000);
  syncChecks.set(g, check);
}
function chooseYear(year, selected) {
  $("year").value = year;
  const group = jobs.filter(j => j.day.slice(0,4) === year)
    .sort((a,b) => a.day.localeCompare(b.day) || Number(a.game)-Number(b.game));
  $("game").replaceChildren(...group.map(j => new Option(gameLabel(j), j.game)));
  const target = group.find(j => j.game === selected) ||
    group.find(j => j.status === "ready") || group.find(j => j.status !== "missing") || group[0];
  $("game").value = target.game;
  return target.game;
}
async function catalog() {
  jobs = await api("games", {}, "0");
  const years = [...new Set(jobs.map(j => j.day.slice(0,4)))].sort().reverse();
  $("year").replaceChildren(...years.map(y => new Option(y,y)));
  if (game) chooseYear(jobs.find(j=>j.game===game).day.slice(0,4),game);
}
$("year").onchange = () => openGame(chooseYear($("year").value));
let refresh;
async function openGame(g) {
  if (pending || loading) {
    if (game) chooseYear(jobs.find(j=>j.game===game).day.slice(0,4),game);
    return;
  }
  loading = true;
  $("year").disabled = $("game").disabled = true;
  try {
    main.inert = true;
    await save();
    clearTimeout(refresh);
    let job = jobs.find((j) => j.game === g);
    video.pause();
    notice();
    status("Загрузка…");
    if (["new", "missing", "failed"].includes(job.status)) {
      status("Ищу видео…");
      const found = await api("locate", {}, g);
      job.lookup = {new:"видео", missing:"нет видео", ready:"разметка"}[found.status];
      chooseYear(job.day.slice(0,4), g);
      if (found.status === "new" && job.status === "failed")
        found.info += " · Последняя ошибка обработки: " + job.info;
      job = {...job, ...found};
    }
    const data = job.status === "ready" ? await api("open", {}, g) : null;
    game = g;
    session = data;
    pollDual();
    switchPosition = null;
    showPlayback(data?.playback);
    showSyncPending(data?.syncPending ?? job.syncPending, data?.syncRunning);
    if (data) data.inDataset = !!data.datasetVersion;
    localStorage.setItem("si-game", g);
    $("game").value = g;
    main.hidden = !data;
    $("prepare").hidden = !!data;
    $("publish").disabled = !data;
    $("format").disabled = $("export").disabled = !data;
    loading = false;
    if (data) {
      $("search").value = "";
      $("filter").value = "all";
      $("quickFrame").disabled = true;
      const noVideo = data.hasVideo === false;
      $("visual").hidden = noVideo;
      document.querySelector(".columns").classList.toggle("textOnly", noVideo);
      $("tools").hidden = $("play").hidden = $("bounds").hidden = datasetOnly();
      $("extraTitle").textContent = datasetOnly() ? "Порядок вопросов" : "Границы вопроса и порядок";
      if (noVideo) { video.removeAttribute("src"); video.load(); }
      else video.src = "/video/" + game;
      go(
        Math.min(
          session.items.length - 1,
          Number(localStorage.getItem("si-pos-" + g)) || 0,
        ),
      );
      status("✓ Сохранено");
    } else {
      status("");
      $("jobTitle").textContent = "Выпуск № " + g + " · " + job.day;
      $("jobInfo").textContent =
        job.info ||
        "Локальная обработка видео, распознавание речи и сбор вложений. Это может занять продолжительное время. Можно продолжать редактировать другие выпуски.";
      if (job.playback && downloadInfo(job.playback))
        $("jobInfo").textContent += " · " + downloadInfo(job.playback);
      $("retryVideo").hidden = job.status !== "missing";
      $("jobInfo").classList.toggle("missingVideo", job.status === "missing");
      $("start").hidden = job.status === "missing";
      $("start").disabled = job.status === "busy";
      $("start").textContent =
        job.status === "busy" ? "Идёт обработка…" : "Подготовить выпуск";
      if (job.status === "busy")
        refresh = setTimeout(async () => {
          if (game === g) {
            await catalog();
            if (game === g) await openGame(g);
          }
        }, 8000);
    }
  } catch (e) {
    if (game) chooseYear(jobs.find(j=>j.game===game).day.slice(0,4),game);
    fail(e);
  } finally {
    main.inert = false;
    loading = false;
    $("year").disabled = $("game").disabled = false;
  }
}
$("game").onchange = () => openGame($("game").value);
$("retryVideo").onclick = () => openGame(game);
$("start").onclick = async () => {
  const g = game;
  $("start").disabled = true;
  try {
    await api("prepare");
    await catalog();
    if (game === g) await openGame(g);
  } catch (e) {
    $("start").disabled = false;
    $("retryVideo").hidden = false;
    fail(e);
  }
};
async function initializeEditor() {
  await catalog();
  if (!jobs.length) throw Error("Нет записей. Сначала создайте индекс видео.");
  const wanted =
    new URLSearchParams(location.search).get("game") ||
    localStorage.getItem("si-game");
  const target = jobs.find(j => j.game === wanted) || jobs[0];
  await openGame(chooseYear(target.day.slice(0,4),target.game));
}
const connectionLabels = {
  online: ["online", "Сервер доступен"],
  connecting: ["SSH…", "Подключение SSH · проверьте терминал"],
  failed: ["SSH error", "Не удалось войти по SSH · проверьте терминал"],
  unavailable: ["offline", "Нет связи с серверным редактором"],
  manual: ["SSH wait", "Откройте SSH-сокет или туннель"],
  offline: ["offline", "Нет связи с локальным прокси"],
};
async function monitorConnection() {
  const badge = $("connection");
  let state = "offline";
  try {
    const response = await fetch("/connection", {cache: "no-store"});
    if (response.ok) state = (await response.json()).status;
  } catch { /* The local proxy may itself be restarting. */ }
  const previous = badge.dataset.state;
  if (state === "offline" && previous === "online") state = "checking";
  badge.hidden = false;
  badge.dataset.state = state;
  const [label, hint] = state === "checking"
    ? ["Проверка…", "Повторная проверка связи"]
    : connectionLabels[state] || connectionLabels.offline;
  badge.textContent = "● " + label;
  badge.title = hint;
  badge.setAttribute("aria-label", hint);
  // A reconnect must never replace unsaved edits or replay a publication.
  if (state === "online" && !game && !loading && !jobs.length)
    await initializeEditor().catch(fail);
  else if (state === "online" && previous !== "online" && game) {
    const job = jobs.find(j => j.game === game);
    if (job?.syncPending && !job.syncRunning) showSyncPending(true, false, game, 0);
  }
  setTimeout(monitorConnection, state === "connecting" || state === "checking" ? 1500 : 5000);
}
if (location.port === "18765") monitorConnection();
else initializeEditor().catch(fail);
