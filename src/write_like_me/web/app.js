// Storage keys retain the original namespace to preserve existing drafts and pending jobs.
const $ = id => document.getElementById(id);
let token = '', current = null, busy = false, dirty = false;
let workspaceId = '';
const labels = {accepted:'可以直接用',edited:'我修改过了',rejected:'还不满意'};
function notice(text, kind='') { $('notice').textContent=text; $('notice').className=kind; }
function draft() {
  if(!workspaceId)return;
  try { localStorage.setItem('personal-voice-draft-v1:' + workspaceId, JSON.stringify({source:$('source').value,final:$('final').value,note:$('note').value,rating:document.querySelector('input[name=rating]:checked').value,current,dirty})); } catch {}
}
function count() { $('source-count').textContent=$('source').value.length+' 字'; $('final-count').textContent=$('final').value.length+' 字'; }
async function api(path, data) {
  const response = await fetch(path, data === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json','X-App-Token':token},body:JSON.stringify(data)});
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || '请求失败，请稍后重试。');
  return value;
}
function controls() {
  $('rewrite').disabled=busy;
  $('source').readOnly=busy;
  $('save').disabled=busy || !current || $('source').value!==current.source;
  $('final').disabled=busy || !current;
  $('copy').disabled=busy || !current;
  $('unload').disabled=busy;
  $('new').disabled=busy;
  $('rewrite').textContent=busy?'正在改写…':'开始改写 →';
}
function show(g, finalText) {
  current=g;
  $('source').value=g.source;
  $('final').value=finalText ?? g.result.text;
  $('raw').textContent=g.result.text;
  $('result-meta').textContent=g.result.truncated?'输出达到长度上限，请检查是否完整':`本次改写 ${g.result.seconds} 秒`;
  count(); controls();
}
async function state() {
  try { const data=await api('/api/state'); if(workspaceId && workspaceId!==data.workspace_id){location.reload();return;} workspaceId=data.workspace_id; token=data.token; $('model-name').textContent=data.model; $('worker').textContent=data.worker; $('dot').style.background=data.worker==='未加载'?'#adb69d':'#a3d887'; }
  catch { $('worker').textContent='本地服务未连接'; }
}
async function history() {
  const data=await api('/api/history');
  $('history-count').textContent=data.items.length >= 100 ? '最近 100 条' : data.items.length;
  const list=$('history-list'); list.replaceChildren();
  if (!data.items.length) {const empty=document.createElement('div');empty.className='empty';empty.textContent='还没有保存记录。你的每一次修改，都可以从这里找回来。';list.append(empty);return;}
  for (const item of data.items) {
    const button=document.createElement('button'); button.className='history-item';
    const text=document.createElement('span');text.className='history-text';text.textContent=item.final_text || item.source;
    const date=document.createElement('span');date.className='history-date';date.textContent=new Date(item.created_at).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'});
    const badge=document.createElement('span');badge.className='badge';badge.textContent=labels[item.rating];
    button.append(text,date,badge);
    button.onclick=()=>{
      if(busy)return;
      if(dirty && !confirm('当前有未保存的修改。要打开这条历史记录吗？'))return;
      show({id:item.generation_id,source:item.source,result:item.result},item.final_text);
      $('note').value=item.note;
      document.querySelector(`input[name=rating][value=${item.rating}]`).checked=true;
      dirty=false;draft();notice('已打开保存记录，可以继续修改并另存一份。');window.scrollTo({top:0,behavior:'smooth'});
    };
    list.append(button);
  }
}
function changed() {dirty=true;count();draft();}
$('source').addEventListener('input',()=>{
  count();controls();draft();
  if(current && $('source').value!==current.source)notice('原文已经改动，请重新改写后再保存，避免把两段文字混在一起。');
});
$('final').addEventListener('input',()=>{document.querySelector('input[value=edited]').checked=true;changed();});
$('note').addEventListener('input',changed);
document.querySelectorAll('input[name=rating]').forEach(el=>el.addEventListener('change',changed));
$('rewrite').onclick=async()=>{
  if (!$('source').value.trim()) return notice('先粘贴一段文字，再开始改写。','error');
  if (dirty && current && !confirm('当前结果还有未保存的修改。继续生成新结果吗？')) return;
  busy=true;controls();notice('正在连接模型。首次加载模型可能需要几分钟，请保留这个页面。');
  try {
    const job=await api('/api/rewrite',{source:$('source').value});
    sessionStorage.setItem('personal-voice-pending-job:' + workspaceId,job.id);
    await watch(job.id);
  } catch(e) {notice(e.message,'error');}
  finally {busy=false;controls();state();}
};
async function watch(id) {
  for (;;) {
    await new Promise(resolve=>setTimeout(resolve,1200));
    const job=await api('/api/job/'+encodeURIComponent(id));
    if(job.status==='error') {sessionStorage.removeItem('personal-voice-pending-job:' + workspaceId);throw new Error(job.error);}
    if(job.status==='done') {
      sessionStorage.removeItem('personal-voice-pending-job:' + workspaceId);
      show(job.generation); $('note').value='';document.querySelector('input[value=accepted]').checked=true;
      dirty=true; draft();
      const result=job.generation.result;
      notice(result.truncated?'输出达到长度上限，可能还没写完。请缩短原文重新生成，或手动补全后保存。':result.has_think_tag?'结果含异常格式，请检查并修改后保存。':'改写完成。你可以直接编辑右侧文字，再保存反馈。',result.truncated||result.has_think_tag?'error':'success');
      return;
    }
    await state();
    notice($('worker').textContent==='正在改写'?'模型正在改写，请稍等……':'正在加载模型，首次使用需要多等一会儿……');
  }
}
$('save').onclick=async()=>{
  if(!current || busy)return;
  if($('source').value!==current.source) {
    controls();
    return notice('原文已经改动，请重新改写后再保存，避免把两段文字混在一起。','error');
  }
  $('save').disabled=true;
  try {
    const result=await api('/api/feedback',{generation_id:current.id,final_text:$('final').value,rating:document.querySelector('input[name=rating]:checked').value,note:$('note').value});
    document.querySelector(`input[value=${result.rating}]`).checked=true;
    dirty=false;draft();notice('已保存：原文、模型输出、你的最终版本和反馈。不会自动用于训练。','success');await history();
  } catch(e) {notice(e.message,'error');} finally {controls();}
};
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText($('final').value);notice('正文已复制。','success');}catch{$('final').focus();$('final').select();notice('请按 ⌘C 复制选中的文字。');}};
$('unload').onclick=async()=>{try{await api('/api/unload',{});await state();notice('模型显存已释放。下次改写会重新加载。');}catch(e){notice(e.message,'error');}};
$('new').onclick=()=>{
  if(dirty && current && !confirm('当前结果还没有保存。要新建一段吗？'))return;
  current=null;dirty=false;
  $('source').value='';$('final').value='';$('note').value='';$('raw').textContent='还没有生成结果。';
  $('result-meta').textContent='等待第一段文字';document.querySelector('input[value=accepted]').checked=true;
  count();controls();draft();notice('可以开始新的一段了。');$('source').focus();
};
async function init() {
  await state();
  try {
    const saved=JSON.parse(localStorage.getItem('personal-voice-draft-v1:' + workspaceId)||'null');
    if(saved) {
      if(saved.current)show(saved.current,saved.final);
      $('source').value=saved.source||'';
      $('note').value=saved.note||'';
      if(labels[saved.rating])document.querySelector(`input[value=${saved.rating}]`).checked=true;
      dirty=!!saved.dirty;
      count();
    }
  } catch {}
  controls();
  if(current && $('source').value!==current.source) {
    notice('原文已经改动，请重新改写后再保存，避免把两段文字混在一起。','error');
  }
  try{await history();}catch(e){notice(e.message,'error');}
  const pending=sessionStorage.getItem('personal-voice-pending-job:' + workspaceId);
  if(pending){busy=true;controls();try{await watch(pending);}catch(e){sessionStorage.removeItem('personal-voice-pending-job:' + workspaceId);notice(e.message,'error');}finally{busy=false;controls();}}
  setInterval(state,10000);
}
init();
