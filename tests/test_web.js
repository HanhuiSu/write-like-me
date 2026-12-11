const assert = require('node:assert/strict');
const {test} = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const oldGeneration = {id:'a', source:'输入 A', result:{text:'输出 A', seconds:1, truncated:false}};
const newGeneration = {id:'b', source:'输入 B', result:{text:'输出 B', seconds:1, truncated:false}};

async function page(source) {
  const elements = new Map(), requests = [], storage = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, {
      value:'', disabled:false, style:{}, addEventListener(){}, replaceChildren(){}, append(){},
    });
    return elements.get(id);
  };
  const radios = ['accepted','edited','rejected'].map(value => ({value, checked:value==='accepted', addEventListener(){}}));
  const saved = {source, current:oldGeneration, final:'编辑后的 A', note:'保留语气', rating:'edited', dirty:true};
  storage.set('personal-voice-draft-v1:demo',JSON.stringify(saved));
  const context = {
    document:{getElementById:get,createElement:()=>({append(){}}),querySelectorAll:()=>radios,
      querySelector:selector=>radios.find(r=>selector.includes('value='+r.value)) || radios.find(r=>r.checked)},
    localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
    sessionStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},
    confirm:()=>true, setInterval(){}, setTimeout:fn=>setTimeout(fn,0),
    fetch:async (url, options)=>{
      const data = options?.body ? JSON.parse(options.body) : null;
      requests.push({url,data});
      let value;
      if(url==='/api/state') value={workspace_id:'demo',token:'test',model:'demo',worker:'未加载'};
      else if(url==='/api/history') value={items:[]};
      else if(url==='/api/rewrite') value={id:'b'};
      else if(url==='/api/job/b') value={status:'done',generation:newGeneration};
      else if(url==='/api/feedback') value={id:'feedback',rating:data.rating};
      else throw new Error('Unexpected URL: '+url);
      return {ok:true,json:async()=>value};
    },
  };
  vm.createContext(context);
  const script = fs.readFileSync(path.join(__dirname,'../src/write_like_me/web/app.js'),'utf8');
  vm.runInContext(script.replace(/init\(\);\s*$/, ''),context);
  await vm.runInContext('init()',context);
  return {get,requests};
}

test('restored changed input cannot save the previous generation', async()=>{
  const p=await page('输入 B');
  assert.equal(p.get('save').disabled,true);
  assert.match(p.get('notice').textContent,/重新改写/);
  p.get('save').disabled=false; // Guard the event as well as the presentation.
  await p.get('save').onclick();
  assert.equal(p.requests.filter(r=>r.url==='/api/feedback').length,0);
});

test('unchanged restored input retains edits and saves the matching generation',async()=>{
  const p=await page('输入 A');
  assert.equal(p.get('save').disabled,false);
  assert.equal(p.get('final').value,'编辑后的 A');
  await p.get('save').onclick();
  const saved=p.requests.find(r=>r.url==='/api/feedback').data;
  assert.equal(saved.generation_id,'a');
  assert.equal(saved.final_text,'编辑后的 A');
});

test('regenerating changed input enables saving only the new generation',async()=>{
  const p=await page('输入 B');
  await p.get('rewrite').onclick();
  assert.equal(p.get('save').disabled,false);
  await p.get('save').onclick();
  assert.equal(p.requests.find(r=>r.url==='/api/feedback').data.generation_id,'b');
});
