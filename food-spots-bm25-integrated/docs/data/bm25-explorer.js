(()=>{
const el=id=>document.getElementById(id), esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const qs=window.BM25_JUDGMENTS, spots=new Map(window.SPOTS.map(s=>[s.id,s]));
const select=el('bm-query'), alg=el('bm-alg'), k=el('bm-k');
qs.forEach(q=>select.add(new Option(q.id+' — '+q.query,q.id))); for(let i=2;i<=15;i++)k.add(new Option(i,i));k.value='8';
function render(){const q=qs.find(q=>q.id===select.value), rows=q.rows, yes=rows.filter(r=>r.rel===1).length,no=rows.filter(r=>r.rel===0).length,missing=rows.length-yes-no;
const part=window.PARTITIONS[alg.value][k.value], lookup=new Map();part.groups.forEach((g,i)=>g.comments.forEach(t=>lookup.set(t,i+1)));
const counts=new Map();function add(label,rel){if(!counts.has(label))counts.set(label,[0,0,0]);counts.get(label)[rel===1?0:rel===0?1:2]++;}
el('bm-need').textContent=q.need;el('bm-metrics').textContent=`Relevant: ${yes} / ${rows.length} retrieved · Irrelevant: ${no} · Unjudged: ${missing} · Judged-only precision: ${(100*yes/(yes+no)).toFixed(1)}% · Precision@10 bounds: ${yes*10}–${(yes+missing)*10}%`;
el('bm-rows').innerHTML=rows.map((r,i)=>{let info='Unmatched or ambiguous review',label='Unmatched / ambiguous';if(r.matches.length===1){const [id,j]=r.matches[0],s=spots.get(id),v=s.reviews[j],c=lookup.get(v.text);label=c?'Cluster '+c:'Not clustered';info=`${esc(s.name)} · ${label}<br>Manual: ${esc(v.axial.join(', ')||'—')}<br>Model: ${esc(v.auto.join(', ')||'—')} (${esc(v.kind)})`;}add(label,r.rel);return `<tr><td>${i+1} · ${esc(r.doc)}</td><td>${esc(r.text)}</td><td>${r.rel===1?'Relevant':r.rel===0?'Irrelevant':'Unjudged'}</td><td>${info}</td></tr>`}).join('');
el('bm-dist').innerHTML=[...counts].map(([l,c])=>`<tr><td>${esc(l)}</td><td>${c[0]}</td><td>${c[1]}</td><td>${c[2]}</td></tr>`).join('');}
[select,alg,k].forEach(x=>x.addEventListener('change',render));render();
})();
