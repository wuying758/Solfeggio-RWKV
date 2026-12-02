'use strict';
const $ = id => document.getElementById(id);
const form = $('review-form');
let items = [], current = null, dirty = false, busy = false;
const ratingWords = ['不可用', '需大改', '需小改', '可用', '优秀'];
for (const [container, name, title] of [['rhythm-ratings', 'rhythm_rating', '节奏质量'], ['phrase-ratings', 'phrase_rating', '乐句质量']]) {
  ratingWords.forEach((word, i) => {
    const label = document.createElement('label');
    const radio = document.createElement('input');
    radio.type = 'radio'; radio.name = name; radio.value = String(i + 1);
    radio.setAttribute('aria-label', `${title} ${i + 1} 分 ${word}`);
    const number = document.createElement('span'); number.className = 'rating-number'; number.textContent = i + 1;
    const caption = document.createElement('span'); caption.className = 'rating-word'; caption.textContent = word;
    label.append(radio, number, caption); $(container).append(label);
  });
}
function message(text, success = false) { $('message').textContent = text; $('message').className = success ? 'message success' : 'message'; }
function setDirty(value) { dirty = value; $('save-state').textContent = value ? '未保存' : '已同步'; $('save-state').className = value ? 'dirty' : ''; }
function visibleItems() { const filter = $('filter').value; return items.filter(x => filter === 'all' || x.review.accepted === (filter === 'pending' ? '' : filter)); }
function neighbor(direction) {
  const position = items.indexOf(current);
  const candidates = visibleItems().filter(item => direction > 0 ? items.indexOf(item) > position : items.indexOf(item) < position);
  return direction > 0 ? candidates[0] : candidates[candidates.length - 1];
}
function renderList() {
  const done = items.filter(x => x.review.accepted !== '').length;
  $('progress-text').textContent = `已审核 ${done} / ${items.length} · 通过 ${items.filter(x => x.review.accepted === 'true').length}`;
  $('progress').max = items.length; $('progress').value = done; $('total').textContent = `${items.length} 首`;
  $('candidate-list').replaceChildren();
  for (const item of visibleItems()) {
    const button = document.createElement('button'); button.type = 'button'; button.className = 'candidate' + (item.id === current?.id ? ' active' : '');
    button.setAttribute('aria-current', String(item.id === current?.id));
    const text = document.createElement('span'); const title = document.createElement('strong'); title.textContent = item.id;
    const subtitle = document.createElement('small'); subtitle.textContent = `P${item.P} · R${item.R}`;
    text.append(title, subtitle); const dot = document.createElement('span');
    dot.className = 'status-dot' + (item.review.accepted === 'true' ? ' accept' : item.review.accepted === 'false' ? ' reject' : '');
    dot.title = item.review.accepted === 'true' ? '已通过' : item.review.accepted === 'false' ? '未通过' : '待审核';
    button.setAttribute('aria-label', `${item.id} P${item.P} R${item.R} ${dot.title}`);
    button.append(text, dot); button.onclick = () => navigate(item); $('candidate-list').append(button);
  }
  $('previous').disabled = !neighbor(-1); $('next').disabled = !neighbor(1);
  if (!visibleItems().length) { const p = document.createElement('p'); p.textContent = '这个筛选下没有曲目'; $('candidate-list').append(p); }
}
function show(item) {
  current = item; form.reset(); message('');
  $('piece-title').textContent = item.id;
  $('piece-tags').replaceChildren();
  for (const [text, grade] of [[`P${item.P} / R${item.R}`, true], [`音高峰值 P${item.pitch_peak}`, false], [item.tonic + ' ' + (item.mode === 'major' ? '大调' : '自然小调'), false]]) {
    const tag = document.createElement('span'); tag.className = 'tag' + (grade ? ' grade' : ''); tag.textContent = text; $('piece-tags').append(tag);
  }
  $('position').textContent = `${String(items.indexOf(item) + 1).padStart(2, '0')} / ${items.length}`;
  $('score').src = item.media.png; $('score').alt = `${item.id} P${item.P}R${item.R} 八小节谱面`;
  const audio = $('audio'); audio.pause(); audio.src = item.media.wav; audio.playbackRate = Number($('speed').value);
  $('file-links').replaceChildren();
  for (const [name, url] of [['PDF', item.media.pdf], ['MIDI', item.media.mid], ['ABC', item.abc]]) {
    const a = document.createElement('a'); a.href = url; a.textContent = name; a.target = '_blank'; a.rel = 'noopener'; $('file-links').append(a);
  }
  $('edits').textContent = '节奏改编位置：' + item.edits.map(x => `第 ${x.bar} 小节第 ${x.beat} 拍`).join('、') + '。留意三连音与普通细分的切换，以及同音重复是否自然。';
  $('cadence').textContent = item.cadence_rewritten ? '末小节改为主音长音，请重点听收尾是否自然。' : '保留原末小节，请听乐句整体是否连贯。';
  const r = item.review;
  form.elements.reviewer.value = r.reviewer || localStorage.getItem('r5-reviewer') || '';
  form.elements.comments.value = r.comments;
  for (const name of ['accepted', 'rhythm_rating', 'phrase_rating']) form.elements[name].value = r[name];
  setDirty(false); renderList();
  history.replaceState(null, '', '#' + item.id); $('main').setAttribute('aria-busy', 'false');
}
function payload() {
  return Object.fromEntries(['accepted', 'rhythm_rating', 'phrase_rating', 'reviewer', 'comments'].map(k => [k, form.elements[k].value]));
}
async function save() {
  if (!current || busy) return false;
  const values = payload();
  if (values.accepted === 'true' && (!['4', '5'].includes(values.rhythm_rating) || !['4', '5'].includes(values.phrase_rating) || !values.reviewer.trim())) {
    message('标记通过前，请填写审核人，并给两项质量都打至少 4 分。'); return false;
  }
  busy = true; $('save').disabled = $('save-next').disabled = true; message('正在保存…');
  // Freeze the form during the write so edits cannot be mistaken for saved data.
  const controls = [...form.querySelectorAll('input, textarea')]; controls.forEach(x => x.disabled = true);
  try {
    const response = await fetch('/api/reviews/' + encodeURIComponent(current.id), {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({...values, revision: current.review.revision})});
    const result = await response.json(); if (!response.ok) throw new Error(result.error || '保存失败');
    current.review = result.review; form.elements.reviewer.value = result.review.reviewer;
    if (result.review.reviewer) localStorage.setItem('r5-reviewer', result.review.reviewer);
    setDirty(false); renderList(); message('已保存到本机审核表。', true); return true;
  } catch (error) { message(error.message || '连接失败，请确认本地服务仍在运行。'); return false; }
  finally { busy = false; controls.forEach(x => x.disabled = false); $('save').disabled = $('save-next').disabled = false; }
}
async function navigate(item) {
  if (!item || busy || item === current) return;
  if (dirty && !await save()) return;
  show(item);
}
form.addEventListener('input', () => { setDirty(true); message(''); });
form.addEventListener('change', () => { setDirty(true); message(''); });
form.onsubmit = event => { event.preventDefault(); save(); };
$('save-next').onclick = async () => {
  const next = neighbor(1);
  if (await save()) {
    if (next) show(next);
    else message('已保存，当前筛选下已到最后一首。', true);
  }
};
$('previous').onclick = () => navigate(neighbor(-1));
$('next').onclick = () => navigate(neighbor(1));
$('filter').onchange = renderList;
$('speed').onchange = () => { $('audio').playbackRate = Number($('speed').value); };
window.addEventListener('beforeunload', event => { if (dirty) { event.preventDefault(); event.returnValue = ''; } });
fetch('/api/candidates').then(async response => {
  const data = await response.json(); if (!response.ok) throw new Error(data.error);
  items = data.items;
  show(items.find(x => x.id === location.hash.slice(1)) || items.find(x => !x.review.accepted) || items[0]);
}).catch(error => { message('载入失败：' + error.message); $('piece-title').textContent = '无法载入候选'; });
