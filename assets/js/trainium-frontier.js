/*
 * Research plates for "Four Hours to Frontier".
 *
 * Vendored verbatim from the inline module scripts on the published article
 * (https://techblog.loka.com/trainium-frontier-challenge/, retrieved
 * 2026-12-12), so the plates behave as they do there. Each block is wrapped in
 * a guard that returns when its plate is absent, because this file is loaded
 * per-post through the layout's custom_js hook and the originals assume their
 * markup is present. Nothing else is changed: colour lives in the stylesheet,
 * not here.
 */


// AutoResearch loop: animates the wires and steps through the four notes.
(function () {
	if (!document.querySelector('#autoresearch-loop')) return;
	var e=document.querySelector(`#autoresearch-loop`),t=[...e.querySelectorAll(`[data-wire]`)].map(e=>({phase:Number(e.dataset.wire),start:Number(e.dataset.start),end:Number(e.dataset.end),pulse:e.querySelector(`.pulse`)})),n=[...e.querySelectorAll(`[data-chip]`)],r=[...e.querySelectorAll(`[data-note]`)],i=e.querySelector(`.static-note`),a=matchMedia(`(prefers-reduced-motion: reduce)`),o=3700,s=!1,c=0,l=0,u=0,d=-1;function f(){let e=Math.floor(c/o),i=c/o-e;d!==e&&(d=e,r.forEach((t,n)=>{t.hidden=n!==e}));for(let{phase:n,start:r,end:a,pulse:o}of t){let t=Math.max(0,(i-r)/(a-r))*125,s=Math.max(0,t-25),c=Math.max(0,Math.min(t,100)-s);o.setAttribute(`opacity`,n===e&&c>0?`1`:`0`),n===e&&o.setAttribute(`stroke-dasharray`,`0 `+s+` `+c+` 101`)}n.forEach((t,n)=>{let r=Math.max(0,1-Math.abs(i*21-2-(n%4+Math.floor(n/4))*2)/4);t.setAttribute(`opacity`,e===1?String(r*.85):`0`)})}function p(e){u&&(c=(c+e-u)%(o*r.length)),u=e,f(),l=requestAnimationFrame(p)}function m(){cancelAnimationFrame(l),u=0,i.hidden=!a.matches,a.matches?(c=0,f(),r.forEach(e=>{e.hidden=!0}),d=-1):s&&!document.hidden&&(l=requestAnimationFrame(p))}a.addEventListener(`change`,m),document.addEventListener(`visibilitychange`,m),new IntersectionObserver(([e])=>{s=e.isIntersecting,m()}).observe(e),m();
})();


// Experiment workspace: fullscreen toggle for the embedded graph.
(function () {
	if (!document.querySelector('#autoresearch-workspace .workspace-panel')) return;
	var e=document.querySelector(`#autoresearch-workspace .workspace-panel`),t=e?.querySelector(`.workspace-expand`),n=e?.querySelector(`.workspace-status`);e&&t&&n&&document.fullscreenEnabled&&typeof e.requestFullscreen==`function`&&(t.hidden=!1,t.addEventListener(`click`,async()=>{n.textContent=``;try{document.fullscreenElement===e?await document.exitFullscreen():await e.requestFullscreen()}catch{n.textContent=document.fullscreenElement===e?`Use Escape to exit fullscreen.`:`Fullscreen is unavailable. You can open the workspace in a new tab.`}}),e.addEventListener(`fullscreenchange`,()=>{let n=document.fullscreenElement===e;t.textContent=n?`Exit fullscreen`:`Expand workspace`,n||t.focus({preventScroll:!0})}));
})();


// Training frontier: budget/score views and the record replay.
(function () {
	if (!document.querySelector('#campaign-frontier')) return;
	var e=document.querySelector(`#campaign-frontier`),t=e.querySelector(`.frontier-controls`),n=e.querySelector(`[name="frontier-budget"]`),r=e.querySelector(`[name="frontier-metric"]`),i=[...e.querySelectorAll(`[data-view]`)],a=matchMedia(`(prefers-reduced-motion: reduce)`),o=500,s=2500,c=i[0],l=[],u=0,d=!1,f;function p(e,t){let n=t.querySelector(`[data-reading]`),i=`Run `+e.dataset.run;n.title=e.dataset.title,n.querySelector(`[data-point-run]`).textContent=i,n.querySelector(`[data-point-value]`).textContent=e.dataset.result+(r.value===`core`?` CORE`:` BPB`)}function m(){for(let e of l)e[u-1]?.classList.remove(`current`),e[u].classList.remove(`pending`),e[u].classList.add(`current`);c.querySelector(`[data-run]:is(:hover, :focus)`)||p(l[0][u].querySelector(`[data-run]`),c)}function h(){u=0;for(let e of l)for(let t of e)t.classList.remove(`current`),t.classList.toggle(`pending`,!a.matches);a.matches?p(c.querySelector(`.desktop [data-best]`),c):m(),g()}function g(){if(window.clearTimeout(f),a.matches||!d||document.hidden)return;let e=u===l[0].length-1;f=window.setTimeout(()=>{e&&!c.querySelector(`[data-run]:focus`)?h():(e||(u++,m()),g())},e?s:o)}function _(){for(let e of i)e.hidden=e.dataset.view!==n.value+`-`+r.value,e.hidden||(c=e);l=[...c.querySelectorAll(`svg`)].map(e=>[...e.querySelectorAll(`[data-step]`)]),h()}for(let e of i)for(let t of e.querySelectorAll(`[data-run]`))t.addEventListener(`pointerenter`,()=>p(t,e)),t.addEventListener(`focus`,()=>p(t,e));n.addEventListener(`change`,_),r.addEventListener(`change`,_),a.addEventListener(`change`,h),document.addEventListener(`visibilitychange`,g),new IntersectionObserver(([e])=>{d=e.isIntersecting,g()}).observe(e),t.hidden=!1,_();
})();


// Checkpoint plate: the frozen-table-head slider and its description.
(function () {
	if (!document.querySelector('#freeze-count')) return;
	var e=document.querySelector(`#freeze-count`),t=e.closest(`figure`);function n(){let n=e.valueAsNumber,r=Number(e.max);t.querySelector(`output`).textContent=`${n} / ${r}`,t.querySelectorAll(`.head-row span`).forEach((e,t)=>e.classList.toggle(`frozen`,t<n));let i=`All heads can still learn. The writer is waiting for a frozen head.`;n===r?i=`All heads are eligible to write. Finalization still has to finish the checkpoint.`:n>0&&(i=`The writer can serialize ${n===1?`head 1`:`heads 1–${n}`}. ${r-n===1?`The last head can still learn.`:`The other ${r-n} can still learn.`}`),t.querySelector(`#freeze-description`).textContent=i}e.addEventListener(`input`,n),n();
})();
