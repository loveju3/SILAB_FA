// 設計試跑：log 依「=== 段落 ===」分區、✓／✗ 標色、略過提示與 HTML 跳脫；不需瀏覽器或資料檔。
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const elements=new Map();
function element(id){
  if(!elements.has(id))elements.set(id,{id,innerHTML:'',textContent:'',hidden:false,value:'',checked:false,disabled:false,options:[],listeners:{},
    classList:{toggle(){},add(){},remove(){}},addEventListener(name,fn){this.listeners[name]=fn;},
    querySelectorAll(){return[];},querySelector(){return element('option');}});
  return elements.get(id);
}
const context=vm.createContext({document:{getElementById:element,querySelectorAll:()=>[],querySelector:()=>element('container')},
  location:{hash:''},history:{replaceState(){}},setTimeout:()=>1,clearTimeout(){},console,
  fetch:async()=>({ok:true,json:async()=>({devices:[],sources:[],experiments:[],skipped:0,job:null})})});
vm.runInContext(fs.readFileSync(require('node:path').join(__dirname,'app.js'),'utf8'),context);
(async()=>{
  await new Promise(setImmediate);
  const log='[挑選] 自動挑選 → T00126\n[略過] C-LR：沒有 encoder\n\n=== 0. 輸入 ===\n  原文  <b>那台</b>\n\n=== 核對 ===\n  逐步重算一致 True\n  答案 device_id D12  ✓\n  答案 category x  ✗\n';
  context.log=log;
  const parsed=vm.runInContext('parseDemoLog(log)',context);
  assert.equal(parsed.notes.length,2);
  assert.equal(JSON.stringify(parsed.sections.map(s=>s.title)),JSON.stringify(['0. 輸入','核對']));
  assert.equal(parsed.sections[0].lines.at(-1),'  原文  <b>那台</b>','段尾空行被移除');
  context.run={section:'3',title:'共用管線',state:'completed',seconds:1.23,exit_code:0,command:'python demo.py --ticket T00126',log};
  const html=vm.runInContext('demoRunHtml(run)',context);
  assert.ok(html.includes('&lt;b&gt;那台&lt;/b&gt;')&&!html.includes('<b>那台</b>'),'原文需跳脫');
  assert.ok(html.includes('<span class="demo-ok">✓</span>')&&html.includes('<span class="demo-bad">✗</span>'));
  assert.ok(html.includes('<p class="demo-bad">[略過] C-LR'),'略過提示要標示');
  assert.ok(html.includes('完成 · 1.2 秒 · exit 0'));
  assert.ok(html.includes('<summary>0. 輸入</summary>'));
  context.run={section:'6',title:'量測',state:'queued',command:'x',log:''};
  assert.ok(vm.runInContext('demoRunHtml(run)',context).includes('等待前面的試跑完成'));
  console.log('Demo rendering: sections, marks, notes and escaping passed.');
})().catch(error=>{console.error(error);process.exitCode=1;});
