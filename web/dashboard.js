// Dashboard view (Streamlit component v2, mounted by dashboard_page.py).
// All text and numbers come from src/dashboard_data.py. Every value goes through esc().
const TABS = ['ภาพรวม', 'ทำนาย', 'สร้างโจทย์', 'เสียงผู้ใช้', 'สมุดทดลอง'];
const LEVELS = [[0, 'ทุกระดับ'], [1, 'ระดับ 1'], [2, 'ระดับ 2'], [3, 'ระดับ 3']];
const MODES = [['', 'ทุกโหมด'], ['question', 'ข้อเดี่ยว'], ['mini_test', 'Mini'], ['mock_test', 'Mock']];
const DECISIONS = { keep: 'เก็บไว้', undecided: 'ยังไม่ตัดสิน', revert: 'ถอนออก', none: 'ไม่ระบุ' };
const LEVEL_COLOR = { 1: '#84a94d', 2: '#a855f7', 3: '#ef4444' };
const REVIEWS_STEP = 20, CARDS_FIRST = 12;

const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const each = (list, f) => list.map(f).join('');
const act = (name, value = '') => `type="button" data-act="${name}" data-v="${esc(value)}"`;
const seg = (name, options, current, cls = '') =>
  `<div class="seg ${cls}" role="group">${each(options, ([v, n]) => `<button ${act(name, v)} aria-pressed="${v === current}">${esc(n)}</button>`)}</div>`;
const bar = (name, value, width, height = '') =>
  `<div class="hb"><div><span>${esc(name)}</span><span class="num">${esc(value)}</span></div><div class="tr"${height && ` style="height:${height}"`}><i style="width:${width}%"></i></div></div>`;
const f3 = (v) => (v == null ? '–' : v.toFixed(3));

function overview(D, S) {
  const F = D.forecast, B = D.backtest, V = D.voice;
  let w = 0;
  const all = F.groups.flatMap((g) => g.chapters), c = all.find((x) => x.id === (S.ch || F.first));
  const row = (x) => {
    const label = `${x.name} ${F.years.length} ปีก่อน ${x.past.join(', ')} ข้อ ทำนาย ${x.slots.length} ข้อ`;
    return `<button ${act('ch', x.id)} class="row" aria-pressed="${x === c}" aria-label="${esc(label)}"><span>${esc(x.name)}</span>`
      + each(x.past, (n) => `<span class="dots">${'<i></i>'.repeat(n)}</span>`)
      + `<span class="dots f">${each(x.slots, (s) => `<i class="${s.numeric ? 'n' : ''}" style="animation-delay:${w++ * 28}ms"></i>`)}</span></button>`;
  };
  const lead = F.year
    ? `หนึ่งจุดคือหนึ่งข้อ จุดเทาคือข้อสอบจริง ${F.years.length} ปีที่ผ่านมา จุดสีคือ ${F.n_slots} ข้อที่โมเดลทำนาย ล็อกไว้เมื่อ ${F.frozen_date} ก่อนสอบจริง กดที่บทเพื่อดูรายละเอียด`
    : 'หนึ่งจุดคือหนึ่งข้อจากข้อสอบจริง คำทำนายจะขึ้นเมื่อรัน python -m src.pipeline freeze-forecast';
  const avg = c.past.length ? (c.past.reduce((a, b) => a + b, 0) / c.past.length).toFixed(1) : '–';
  const maxSkill = Math.max(...c.skills.map((k) => k[1]), 0.1);
  const stars = V.reviews.reduce((a, r) => a + r.stars, 0) / (V.reviews.length || 1);
  const reports = V.reports.count ? `มีรายงานโจทย์ผิด ${V.reports.count} ครั้ง` : 'ยังไม่มีรายงานโจทย์ผิด';
  const gain = B && B.gain;
  const gainText = gain == null ? '' : gain < 0 ? ` และเฉลี่ยแล้วยังแพ้อยู่ ${Math.abs(gain).toFixed(3)}`
    : gain < 0.02 ? ` แต่ชนะห่างเฉลี่ยแค่ ${gain.toFixed(3)}` : ` ชนะห่างเฉลี่ย ${gain.toFixed(3)}`;
  return `<div class="head"><h1>${esc(F.title)}</h1><p class="mu">${esc(lead)}</p></div>
<div class="two"><div class="sheet">
<div class="row yr"><span>บท</span>${each(F.years, (y) => `<span><span class="cc">${String(y).slice(0, 2)}</span>${String(y).slice(2)}</span>`)}<b>${F.year ? `ทำนาย ${F.year}` : ''}</b></div>
${each(F.groups, (g) => `<div><div class="grp"><span>${esc(g.name)}</span><span>${F.year ? `ทำนาย ${g.chapters.reduce((a, x) => a + x.slots.length, 0)} ข้อ` : ''}</span></div>${each(g.chapters, row)}</div>`)}
<div class="lg" style="padding:16px 10px 0"><span class="dots f"><i></i> ข้อเลือกตอบ</span><span class="dots f"><i class="n"></i> ข้อเติมคำตอบ</span></div>
</div>
<div class="det" aria-live="polite">
<div style="display:grid;gap:4px"><h2>${esc(c.name)}</h2><div style="display:flex;align-items:baseline;gap:10px"><span class="big">${c.slots.length}</span><span class="mu">ข้อในปี ${F.year ?? '–'}<br>เฉลี่ย ${c.past.length} ปีก่อน ${avg} ข้อ</span></div>${c.actual == null ? '' : `<p>ข้อสอบจริงออก ${c.actual} ข้อ</p>`}</div>
<div style="display:grid;gap:12px"><h3>ข้อที่คาดว่าจะเจอ</h3>${c.slots.length ? `<ul class="li">${each(c.slots, (s) => `<li><span class="dots f"><i class="${s.numeric ? 'n' : ''}"></i></span><span>${esc(s.skill)}</span><span class="mu sm">ข้อ ${s.no}</span></li>`)}</ul>` : '<p class="mu">ไม่มีข้อจากบทนี้ในคำทำนาย</p>'}</div>
${c.skills.length ? `<div style="display:grid;gap:14px"><h3>น้ำหนักของแต่ละทักษะในบทนี้</h3>${each(c.skills, (k) => bar(k[0], k[1].toFixed(1) + '%', k[1] / maxSkill * 100))}<p class="mu sm">เปอร์เซ็นต์ของน้ำหนักทั้งข้อสอบ ${F.n_skills} ทักษะรวมกันได้ 100%</p></div>` : ''}
</div></div>
<div class="trio">
<button ${act('tab', 1)}><h3>แม่นแค่ไหนเมื่อลองย้อนหลัง</h3>${B && B.wins != null ? `<span class="fig">ชนะ ${B.wins} ใน ${B.folds} ปี</span><span class="dots ok">${each(B.won, (x) => `<i class="${x ? '' : 'no'}"></i>`)}</span><span class="mu sm">เมื่อเทียบกับการนับความถี่ตรงๆ${gainText}</span>` : '<span class="fig">ยังไม่มีผล</span><span class="mu sm">รัน python -m src.pipeline backtest</span>'}</button>
<button ${act('tab', 3)}><h3>ผู้ใช้ให้ดาว</h3>${V.reviews.length ? `<span class="fig">${stars.toFixed(2)} จาก 5</span><span class="st">${'★'.repeat(Math.round(stars))}<s>${'★'.repeat(5 - Math.round(stars))}</s></span><span class="mu sm">จาก ${V.reviews.length} รีวิว ${V.reviews.length < D.few_reviews ? 'จำนวนยังน้อย และ' : ''}${reports}</span>` : `<span class="fig">ยังไม่มีรีวิว</span><span class="mu sm">ดาวที่ให้หลังทำข้อสอบจะขึ้นที่นี่ ${reports}</span>`}</button>
<button ${act('tab', D.waiting.count && !D.runs ? 2 : 1)}><h3>ยังรอข้อมูล</h3>${D.waiting.count ? `<span class="fig">${D.waiting.count} อย่าง</span><span class="mu sm">${esc(D.waiting.text)}</span>` : '<span class="fig">ครบแล้ว</span><span class="mu sm">มีข้อมูลครบทุกส่วนของแดชบอร์ด</span>'}</button>
</div>`;
}

function forecast(D) {
  const F = D.forecast, B = D.backtest, dot = 'abcd';
  const pos = (v) => ((v - B.lo) / (B.hi - B.lo) * 100).toFixed(1);
  const maxTop = F.top.length ? F.top[0][1] : 1;
  const lost = B && B.lost_to_uniform.length ? ` และปี ${B.lost_to_uniform.join(', ')} การเดาเท่ากันทุกทักษะยังชนะเราอยู่` : '';
  const plot = !B ? '' : `<div class="lg" style="margin-bottom:14px">${each(B.methods, (m) => `<span><i class="pt ${dot[B.methods.indexOf(m)]}"></i>${esc(m.name)}</span>`)}</div>
<div class="plot">${each(B.rows, (r) => `<div class="pr"><span class="num">${r.year}</span><div class="ax">${each(r.values.map((v, i) => [v, i]).reverse(), ([v, i]) => `<span class="pt ${dot[i]}" title="${esc(B.methods[i].name)} ${f3(v)}" style="left:${pos(v)}%"></span>`)}<span class="lab num" style="left:${pos(r.values[0])}%">${f3(r.values[0])}</span></div></div>`)}</div>
<div class="tick num">${each(B.ticks, (t) => `<span>${t}</span>`)}</div>`;
  const tables = !B ? '' : `<div style="display:grid;gap:12px"><h2>ค่าเฉลี่ย ${B.folds} ปี</h2><table><thead><tr><th>วิธี</th><th>คลาดเคลื่อน</th><th>10 ทักษะแรกออกจริง</th><th>บทตรง จาก 30</th></tr></thead><tbody>${each(B.summary, (r) => `<tr><td>${esc(r.name)}</td><td class="num">${f3(r.brier)}</td><td class="num">${r.recall10 == null ? '–' : (r.recall10 * 100).toFixed(1) + '%'}</td><td class="num">${r.hits == null ? '–' : r.hits.toFixed(1)}</td></tr>`)}</tbody></table>${B.chapters_close ? '<p class="mu sm">การทายระดับบทของทุกวิธีใกล้กันมาก ความต่างจริงอยู่ที่ระดับทักษะ</p>' : ''}
<details><summary>ดูความคลาดเคลื่อนรายปี</summary><table><thead><tr><th>ปี</th>${each(B.methods, (m) => `<th>${esc(m.short)}</th>`)}</tr></thead><tbody>${each(B.rows, (r) => `<tr><td>${r.year}</td>${each(r.values, (v) => `<td class="num">${f3(v)}</td>`)}</tr>`)}</tbody></table></details></div>`;
  const lock = `<p class="sm mu">คำทำนายถูกล็อก ${esc(F.frozen_date)} เวลา ${esc(F.frozen_time)} น. รหัสตรวจสอบ <code>${esc(F.sha)}</code></p>`;
  const actual = !F.year ? '<h2>ยังไม่ได้ล็อกคำทำนาย</h2><p class="mu">รัน <code>python -m src.pipeline freeze-forecast --target-year 2570</code></p>'
    : !F.score ? `<h2>ผลสอบจริงยังไม่มา</h2><p class="mu">หลังสอบ ให้กรอกบทของแต่ละข้อลงใน <code>results/forecast_${F.year}/actual.csv</code> แล้วรัน <code>score-forecast</code> หน้านี้จะเติมจุดจริงข้างจุดที่ทำนายให้</p>${lock}`
    : `<h2>ทายบทตรง ${F.score.hits} จาก ${F.score.n} ข้อ</h2><p class="mu">คลาดเคลื่อนเฉลี่ยบทละ ${esc(F.score.mae)} ข้อ</p><div class="cmp"><span class="mu sm">บท</span><span class="mu sm">ทำนาย</span><span class="mu sm">ออกจริง</span>${each(F.groups.flatMap((g) => g.chapters), (c) => `<span>${esc(c.name)}</span><span class="dots" style="--dim:var(--ac)">${'<i></i>'.repeat(c.slots.length)}</span><span class="dots r">${'<i></i>'.repeat(c.actual)}</span>`)}</div>${lock}`;
  return `<div class="head"><h1>${esc(B ? B.title : 'ยังไม่มีผลย้อนหลัง')}</h1><p class="mu">${B ? `ซ่อนข้อสอบปีนั้นไว้ ให้แต่ละวิธีทาย แล้ววัดค่าความคลาดเคลื่อน (Brier) ยิ่งอยู่ซ้ายยิ่งแม่น มีแค่ ${B.folds} ปี จึงอ่านเป็นแนวโน้ม${lost}` : 'รัน python -m src.pipeline backtest เพื่อวัดว่าโมเดลแม่นแค่ไหน'}</p></div>${plot}
<div class="sec half"><div style="display:grid;gap:18px">${F.top.length ? `<h2>${F.top.length} ทักษะที่ให้น้ำหนักมากที่สุด</h2>${each(F.top, (k) => bar(k[0], k[1].toFixed(1) + '%', k[1] / maxTop * 100))}` : ''}</div>
<div style="display:grid;gap:40px">${tables}<div class="det" style="position:static">${actual}</div></div></div>`;
}

function quality(Q) {
  if (!Q) {
    return `<h2>คุณภาพจากคนตรวจ</h2><p class="mu">ส่วนนี้ยังไม่มีข้อมูลจริง ทำสามขั้นนี้แล้วผลจะขึ้นเอง</p><ol class="steps"><li><div>สร้างใบให้คะแนนจากข้อสอบ<br><code>python -m src.pipeline eval-sheet --exam exam.json</code></div></li><li><div>ให้คนตรวจกรอกตามเกณฑ์ แล้ววางไฟล์ใน <code>eval/ratings/</code></div></li><li><div>รวมผล<br><code>python -m src.pipeline eval-report</code></div></li></ol>`;
  }
  return `<h2>คุณภาพจากคนตรวจ</h2>${each(Q.rates, (r) => bar(r[0], r[1].toFixed(1) + '%', r[1], '20px'))}<p class="mu sm">ผู้ตรวจ ${Q.raters} คน ให้คะแนน ${Q.n} รายการ${Q.kappa == null ? '' : ` ความเห็นตรงกันเรื่องเฉลย (κ) ${Q.kappa.toFixed(2)}`}</p>`;
}

function runs(D, S) {
  const R = D.runs;
  if (!R) {
    return `<div class="head"><h1>ยังไม่มีการสร้างโจทย์บนเซิร์ฟเวอร์นี้</h1></div>
<div style="display:grid;justify-items:center;text-align:center;gap:22px;padding:40px 0 60px"><div aria-hidden="true" style="display:grid;grid-template-columns:repeat(10,18px);gap:12px">${'<i style="width:18px;height:18px;border-radius:50%;border:1.5px solid #5d6356"></i>'.repeat(30)}</div><h2>สร้างข้อสอบชุดแรก แล้ว 30 วงนี้จะเริ่มถูกฝน</h2><p class="mu" style="max-width:34em">เวลาต่อข้อ จำนวนครั้งที่เรียก AI และด่านที่โจทย์ไม่ผ่านจะขึ้นที่นี่ ถ้ามีไฟล์บันทึกเดิม (.jsonl) ก็อัปโหลดได้</p><div class="cta"><button ${act('home')} class="go">สร้างข้อสอบ</button><button ${act('upload')}>อัปโหลดไฟล์บันทึก</button></div></div>
<div class="sec"><div style="display:grid;gap:18px;max-width:560px">${quality(D.quality)}</div></div>`;
  }
  const M = R.metrics.find((m) => m.id === S.m) || R.metrics[0];
  const show = (m, v) => (v == null ? '–' : v + (m.unit === '%' ? '%' : ''));
  const big = (m) => Math.max(...m.values.map((v) => v ?? 0), 1e-9), mx = big(M);
  const h = Math.min(S.h ?? M.values.length - 1, M.values.length - 1), no = (i) => R.offset + i + 1;
  const cards = S.allCards ? R.metrics : R.metrics.slice(0, CARDS_FIRST), hidden = R.metrics.length - cards.length;
  const top = R.gates.length ? Math.max(R.gates[0][1], 1) : 1;
  return `<div class="head"><h1>${esc(R.title)}</h1>${R.offset ? `<p class="mu">กราฟแสดง ${R.metrics[0].values.length} รอบล่าสุดจากทั้งหมด ${R.n} รอบ</p>` : ''}</div>
<div style="display:grid;gap:16px"><div class="bar" style="align-items:end"><div><h2>${esc(M.name)}</h2><span class="mu sm">แต่ละแท่งคือหนึ่งรอบ แตะแท่งเพื่ออ่านค่า</span></div><div style="text-align:right"><span class="fig">${esc(show(M, M.values[h]))}</span><div class="mu sm">${M.unit && M.unit !== '%' ? esc(M.unit) + ', ' : ''}รอบที่ ${no(h)}</div></div></div>
<div class="cols">${each(M.values.map((v, i) => [v, i]), ([v, i]) => `<button ${act('h', i)} class="${i === h ? 'on' : ''}" aria-label="รอบที่ ${no(i)} ${esc(show(M, v))}"><i style="height:${v == null ? 0 : Math.max(1, v / mx * 100)}%"></i></button>`)}</div>
<div class="bar mu sm"><span>รอบที่ ${no(0)}</span><span>รอบล่าสุด</span></div></div>
<div class="sec" style="margin-top:36px"><div><h2>ตัวชี้วัดทั้งหมดในไฟล์บันทึก</h2><p class="mu">ตัวเลขบนการ์ดคือค่าของรอบล่าสุด กดการ์ดเพื่อดูกราฟใหญ่ ตัวชี้วัดที่เพิ่มในโค้ดวันหลังจะได้การ์ดของตัวเองทันที</p></div>
<div class="mets">${each(cards, (m) => { const x = big(m); return `<button ${act('m', m.id)} class="met" aria-pressed="${m === M}"><span class="sm mu" style="overflow-wrap:anywhere">${esc(m.name)}</span><span style="font-size:27px;line-height:1.1;font-weight:600">${esc(show(m, m.values[m.values.length - 1]))}</span><span class="sp" aria-hidden="true">${each(m.values, (v) => `<i style="height:${v == null ? 0 : Math.max(4, v / x * 100)}%"></i>`)}</span></button>`; })}</div>${hidden ? `<button ${act('allCards', 1)} class="more">ดูอีก ${hidden} ตัวชี้วัด</button>` : ''}</div>
<div class="sec half"><div style="display:grid;gap:18px"><h2>โจทย์หายไปที่ด่านไหน</h2>${R.gates.length ? each(R.gates, (k) => bar(k[0], k[1] + ' ข้อ', k[1] / top * 100, '20px')) + '<p class="mu sm">นับเฉพาะรอบที่สร้างสำเร็จ ไม่รวมข้อที่หยิบจากคลัง</p>' : '<p class="mu">ยังไม่มีรอบที่สร้างสำเร็จ</p>'}${R.failed ? `<div class="warn"><h3>รอบที่ล้มเหลว ${R.failed.count} รอบ</h3><p class="mu sm">ล่าสุด ${esc(R.failed.when)}: ${esc(R.failed.text)}</p></div>` : ''}</div>
<div style="display:grid;gap:18px;align-content:start">${quality(D.quality)}</div></div>`;
}

function voice(D, S) {
  const V = D.voice, P = V.reports;
  const rows = V.reviews.filter((r) => (!S.lv || r.level === S.lv) && (!S.md || r.mode === S.md));
  const cnt = [5, 4, 3, 2, 1].map((n) => rows.filter((r) => r.stars === n).length), mx = Math.max(1, ...cnt);
  const avg = rows.length ? (rows.reduce((a, r) => a + r.stars, 0) / rows.length).toFixed(2) : '–';
  const shown = rows.slice(0, S.more), left = rows.length - shown.length, L = P.latest;
  const report = !L ? '<h2>ยังไม่มีรายงานโจทย์ผิด</h2><p class="mu sm">ปุ่มรายงานอยู่ใต้ข้อสอบทุกชุด</p>'
    : `<h2>รายงานโจทย์ผิด ${P.count} ครั้ง</h2><p>${P.count > 1 ? 'ล่าสุด: ' : ''}${esc(L.chapter)}${L.skill ? ', ' + esc(L.skill) : ''}<br><span class="mu">แจ้งว่า${esc(L.category)} เมื่อ ${esc(L.when)} ในระดับ ${L.level}</span></p>${P.count > 1 ? each(P.chapters, (c) => bar(c[0], c[1] + ' ครั้ง', c[1] / P.chapters[0][1] * 100)) : ''}<p class="mu sm">ใช้หาว่าบทไหนมีปัญหาบ่อย ไม่ใช่อัตราโจทย์ผิด เพราะนับเฉพาะคนที่กดแจ้ง ตัวเลขนี้ไม่เปลี่ยนตามตัวกรองด้านบน</p>`;
  return `<div class="head"><h1>${V.reviews.length ? `ผู้ใช้ให้ ${avg} ดาว จาก ${rows.length} รีวิว` : 'ยังไม่มีรีวิวจากผู้ใช้'}</h1><p class="mu">เลือกระดับความยาก แล้วสีทั้งหน้าจะเปลี่ยนตามระดับ เหมือนตอนทำข้อสอบ</p><div class="fil">${seg('lv', LEVELS, S.lv)}${seg('md', MODES, S.md)}</div></div>
<div class="half"><div style="display:grid;gap:44px"><div style="display:grid;gap:14px"><h2>ให้กี่ดาวกันบ้าง</h2>${each(cnt.map((x, i) => [5 - i, x]), ([n, x]) => `<div style="display:grid;grid-template-columns:62px minmax(0,1fr) 28px;gap:12px;align-items:center"><span>${n} ดาว</span><div class="tr" style="height:18px"><i style="width:${x / mx * 100}%"></i></div><span class="num" style="text-align:right">${x}</span></div>`)}</div>
<div class="det" style="position:static">${report}</div></div>
<div><h2 style="margin-bottom:14px">รีวิวล่าสุด</h2>${each(shown, (r) => `<div class="rv"><span>${esc(r.name)}</span><span class="st" aria-label="${r.stars} ดาว">${'★'.repeat(r.stars)}<s>${'★'.repeat(5 - r.stars)}</s></span><span class="mu sm">${esc(r.sub)}</span><span class="mu sm"><i class="lv" style="background:${LEVEL_COLOR[r.level] || LEVEL_COLOR[1]}"></i>ระดับ ${r.level}, ${esc(r.when)}</span></div>`)}${left ? `<button ${act('more', S.more + REVIEWS_STEP)} class="more">ดูรีวิวเก่ากว่านี้ (อีก ${left})</button>` : ''}${rows.length ? '' : `<p class="mu" style="padding:20px 0">${V.reviews.length ? 'ยังไม่มีรีวิวในตัวกรองนี้ ลองเลือกระดับหรือโหมดอื่น' : 'ให้ดาว 1–5 หลังทำข้อสอบ แล้วรีวิวจะขึ้นที่นี่'}</p>`}</div></div>`;
}

function experiments(D, S) {
  const E = D.experiments, count = (d) => E.filter((e) => e.decision === d).length;
  const kinds = [['', 'ทั้งหมด'], ['keep', 'เก็บไว้'], ['undecided', 'ยังไม่ตัดสิน']];
  for (const d of new Set(E.map((e) => e.decision))) if (!kinds.some((k) => k[0] === d)) kinds.push([d, DECISIONS[d] || d]);
  const open = count('undecided') + count('none'), or = (v) => esc(v || 'ไม่ได้บันทึก');
  if (!E.length) return '<div class="head"><h1>ยังไม่มีบันทึกการทดลอง</h1><p class="mu">เพิ่มได้จากฟอร์มด้านล่าง หรือรัน python -m src.pipeline log-experiment</p></div>';
  const item = (e, i) => (S.ex && e.decision !== S.ex ? '' : `<div data-key="${i}"><button ${act('o', i)} class="ex" aria-expanded="${S.o === i}"><span class="mu num">${esc(e.date)}</span><span class="t">${esc(e.change)}</span><span class="pill${e.decision === 'keep' ? '' : ' u'}">${esc(DECISIONS[e.decision] || e.decision)}</span></button>${S.o !== i ? '' : `<div class="ba"><div><span class="mu sm">ก่อน</span><br>${or(e.before)}</div><div class="ar mu" aria-hidden="true">→</div><div><span class="mu sm">หลัง</span><br>${or(e.after)}</div><div style="grid-column:1/-1;border-top:1px solid #262922;padding-top:14px"><span class="mu sm">วัดด้วย</span> ${or(e.metric)}<br><span class="mu sm">หมายเหตุ</span> ${esc(e.note || 'ไม่มี')}${each(e.extra, (x) => `<br><span class="mu sm">${esc(x[0])}</span> ${esc(x[1])}`)}</div></div>`}</div>`);
  return `<div class="head"><h1><span class="nb">ทดลองไป ${E.length} ครั้ง</span> <span class="nb">เก็บไว้ใช้ ${count('keep')}</span></h1><p class="mu">${open ? `อีก ${open} รายการยังไม่ตัดสิน ` : ''}กดแต่ละรายการเพื่อดูผลก่อนและหลังแก้</p>${seg('ex', kinds, S.ex, 'fit')}</div>${E.map(item).join('')}`;
}

const VIEWS = [overview, forecast, runs, voice, experiments];

function page(D, S) {
  const level = S.tab === 3 ? S.lv || 1 : 1;
  return `<div class="app l${level}">${each([1, 2, 3], (n) => `<div class="aura a${n}${n === level ? ' on' : ''}"></div>`)}<div class="wrap">
<div class="bar"><nav class="nav" aria-label="หน้าในแดชบอร์ด">${each(TABS.map((n, i) => [n, i]), ([n, i]) => `<button ${act('tab', i)} aria-pressed="${i === S.tab}">${n}</button>`)}</nav><button ${act('home')} class="back sm">← หน้าหลัก</button></div>
<div data-key="tab${S.tab}">${VIEWS[S.tab](D, S)}</div></div></div>`;
}

// Update the page in place, so focus, transitions and the fill animation survive a click.
function morph(from, to) {
  const a = [...from.childNodes], b = [...to.childNodes];
  b.forEach((n, i) => {
    const o = a[i];
    if (!o) from.appendChild(n);
    else if (o.nodeType !== n.nodeType || o.nodeName !== n.nodeName || (n.dataset && o.dataset.key !== n.dataset.key)) o.replaceWith(n);
    else if (n.nodeType === 3) { if (o.data !== n.data) o.data = n.data; }
    else {
      for (const { name } of [...o.attributes]) if (!n.hasAttribute(name) && name !== 'open') o.removeAttribute(name);
      for (const { name, value } of n.attributes) if (o.getAttribute(name) !== value) o.setAttribute(name, value);
      morph(o, n);
    }
  });
  a.slice(b.length).forEach((o) => o.remove());
}

// Open Streamlit's own file picker below the page. Streamlit loads that widget late, so wait for it briefly.
function openUploader(tries = 20) {
  const input = document.querySelector('.st-key-dash_run_up input[type="file"]');
  if (input) input.click();
  else if (tries) setTimeout(openUploader, 100, tries - 1);
}

const mounted = new WeakMap();

export default function (component) {
  const { data, parentElement, setStateValue, setTriggerValue } = component;
  const root = parentElement.querySelector('#dash'), host = parentElement.host || root;
  let inst = mounted.get(root);
  if (!inst) {
    inst = { S: { tab: data.tab || 0, ch: '', m: '', h: null, lv: 0, md: '', ex: '', o: 1, more: REVIEWS_STEP, allCards: 0 } };
    mounted.set(root, inst);
  }
  const { S } = inst;
  const draw = () => {
    const t = document.createElement('template');
    t.innerHTML = page(data.page, S);
    morph(root, t.content);
    host.dataset.dashLevel = S.tab === 3 ? S.lv || 1 : 1;
  };
  const read = (e) => {
    const b = e.target.closest && e.target.closest('[data-act]');
    return b && [b.dataset.act, b.dataset.v];
  };
  const hover = (e) => {
    const hit = read(e);
    if (hit && hit[0] === 'h' && S.h !== +hit[1]) { S.h = +hit[1]; draw(); }
  };
  root.onmouseover = hover;
  root.onfocusin = hover;
  root.onclick = (e) => {
    const hit = read(e);
    if (!hit) return;
    const [name, v] = hit;
    if (name === 'home') return setTriggerValue('home', true);
    if (name === 'upload') return openUploader();
    if (name === 'o') S.o = S.o === +v ? -1 : +v;
    else if (name === 'ch' || name === 'md') S[name] = v;
    else if (name === 'm') { S.m = v; S.h = null; }
    else if (name === 'ex') { S.ex = v; S.o = -1; }
    else S[name] = +v;
    if (name === 'lv' || name === 'md') S.more = REVIEWS_STEP;
    draw();
    if (name === 'tab') {
      setStateValue('tab', S.tab);
      if (root.getBoundingClientRect().top < 0) root.scrollIntoView();
    }
  };
  draw();
}
