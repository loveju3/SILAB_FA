const $ = (id) => document.getElementById(id);
const fields = ['device_id', 'category', 'urgency', 'duplicate_of'];
const names = {device_id:'設備', category:'分類', urgency:'急迫性', duplicate_of:'重複工單'};
const reasons = {wrong_value:'預測值與正解不同', abstention_requires_both_null:'應同時將 device 與 category 填 null 才算正確棄答', false_positive:'誤報重複：正解不是重複工單', false_negative:'漏判重複：應指向前一張工單', wrong_target:'指錯工單，同時計入 FP 與 FN', missing_prediction:'缺少這筆預測', invalid_prediction:'預測格式無效，依官方規則處理'};
const state = {data:null, page:0, devices:[], predictionFile:null};
const pageSize = 15;
function esc(value){return String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function valueText(value){return value === undefined ? '未輸出' : value === null ? 'null' : typeof value === 'object' ? JSON.stringify(value) : String(value);}
function formatValue(value){return esc(valueText(value));}
function scoreText(summary){return `加權總分 ${summary.total.toFixed(6)} · 分類 macro-F1 ${summary.metrics.category.toFixed(6)}`;}
function message(id, text, error=false){const el=$(id);el.textContent=text;el.hidden=!text;el.classList.toggle('error',error);}
async function api(url, options){let response;try{response=await fetch(url, options);}catch{throw new Error('無法連線到本機工具。請確認啟動工具的視窗仍開啟。');}const data=await response.json();if(!response.ok)throw new Error(data.error || '操作失敗');return data;}
function navigate(page){document.querySelectorAll('.page').forEach(el=>el.hidden=el.id!==`page-${page}`);document.querySelectorAll('.nav').forEach(el=>{el.classList.toggle('active',el.dataset.page===page);el.setAttribute('aria-current',el.dataset.page===page?'page':'false');});$('breadcrumb').textContent=({lookup:'工單查詢',agent:'智慧問答 Agent',training:'模型訓練',demos:'設計試跑'})[page]||'評分分析';history.replaceState(null,'',`#${page}`);if(page==='agent')refreshAgent();else clearTimeout(agentTimer);if(page==='training')refreshTraining();else clearTimeout(trainingTimer);if(page==='demos')refreshDemos();else clearTimeout(demoTimer);if(page==='evaluate'){refreshExperiments();refreshBatchModels();}}
document.querySelectorAll('.nav').forEach(el=>el.addEventListener('click',()=>navigate(el.dataset.page)));
function setFile(file){if(!file)return;state.predictionFile=file;$('file-label').textContent=file.name;$('file-hint').textContent=`${(file.size/1024).toFixed(1)} KB · 已選取，按「開始評分」`;$('evaluation-status').hidden=true;}
$('prediction-file').addEventListener('change',e=>setFile(e.target.files[0]));
['dragenter','dragover'].forEach(event=>$('drop-zone').addEventListener(event,e=>{e.preventDefault();$('drop-zone').classList.add('dragging');}));
['dragleave','drop'].forEach(event=>$('drop-zone').addEventListener(event,e=>{e.preventDefault();$('drop-zone').classList.remove('dragging');if(event==='drop')setFile(e.dataTransfer.files[0]);}));
$('gold-source').addEventListener('change',()=>{$('gold-file-label').hidden=$('gold-source').value!=='custom';});
$('gold-file').addEventListener('change',()=>{$('gold-file-label').textContent=$('gold-file').files[0]?.name||'選擇標準答案檔';});
async function evaluate(baseline=false){
  const controls=document.querySelectorAll('.setup input,.setup select,.setup button,#baseline');
  controls.forEach(el=>el.disabled=true);
  message('evaluation-status',baseline?'正在執行 Baseline 並評分…':'正在計算分數與整理錯誤…');
  try{
    const gold=$('gold-source').value;
    const payload={gold,baseline};
    if(gold==='custom'){
      const file=$('gold-file').files[0];if(!file)throw new Error('請先選擇自訂標準答案檔。');
      if(file.size>8*1024*1024)throw new Error('答案檔請小於 8 MB。');
      payload.gold_content=await file.text();payload.gold_name=file.name;
    }
    if(!baseline){
      const file=state.predictionFile;if(!file)throw new Error('請先點擊上方區域選擇預測 JSONL 檔，或載入 Baseline 範例。');
      if(file.size>8*1024*1024)throw new Error('預測檔請小於 8 MB。');
      payload.prediction_content=await file.text();payload.prediction_name=file.name;
    }
    const result=await api('/api/evaluate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    acceptResult(result);
    message('evaluation-status',`評分完成 · ${result.summary.gold_count} 筆工單 · ${scoreText(result.summary)} · 總耗時 ${result.timing.total_seconds.toFixed(3)} 秒 · 報告已儲存在 helper_tool/reports/ui/${result.run_id}`);
  }catch(error){message('evaluation-status',error.message,true);}
  finally{controls.forEach(el=>el.disabled=false);}
}
$('evaluate').addEventListener('click',()=>evaluate());$('baseline').addEventListener('click',()=>evaluate(true));
function acceptResult(result){
  state.data=result;state.page=0;$('error-search').value='';$('field-filter').value='';
  $('result-filter').value=result.summary?'errors':'all';
  $('result-filter').querySelector('[value="all"]').disabled=!result.records;
  $('result-filter').querySelector('[value="errors"]').disabled=!result.summary;
  $('field-filter').disabled=!result.summary;
  renderResults();refreshExperiments();
}
$('test-dataset').addEventListener('change',()=>{$('test-file-label').hidden=$('test-dataset').value!=='custom';});
$('test-file').addEventListener('change',()=>{$('test-file-label').textContent=$('test-file').files[0]?.name||'選擇測試資料檔';});
$('test-limit').addEventListener('change',()=>{$('limit-hint').hidden=$('test-limit').value!=='2gb';});
$('experiment-form').addEventListener('submit',async event=>{
  event.preventDefault();
  const controls=document.querySelectorAll('.setup input,.setup select,.setup button,#baseline');
  controls.forEach(el=>el.disabled=true);
  message('evaluation-status','正在執行預測、評分與整理結果，請稍候…');
  try{
    const payload={dataset:$('test-dataset').value,method:$('test-method').value,limit:$('test-limit').value,output_dir:$('output-dir').value,model_path:$('model-path').value};
    if(payload.dataset==='custom'){
      const file=$('test-file').files[0];if(!file)throw new Error('請選擇測試資料檔。');
      if(file.size>8*1024*1024)throw new Error('測試資料檔請小於 8 MB。');
      payload.dataset_content=await file.text();payload.dataset_name=file.name;
    }
    const result=await api('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    acceptResult(result);
    const report=result.summary?`${scoreText(result.summary)} · ${result.errors.length} 筆有錯`:'沒有標準答案，已產生預測但未評分';
    message('evaluation-status',`完成 ${result.execution.count} 筆 · 總耗時 ${result.timing.total_seconds.toFixed(3)} 秒 · ${report}\n預測檔：${result.execution.output_path}`);
    $('results').scrollIntoView({behavior:'smooth',block:'start'});
  }catch(error){message('evaluation-status',error.message,true);}
  finally{controls.forEach(el=>el.disabled=false);}
});
function renderResults(){
  const {summary:s,label,downloads}=state.data;
  $('empty-evaluation').hidden=true;$('results').hidden=false;$('run-label').textContent=label;
  for(const [id,name] of [['download-csv','errors.csv'],['download-json','summary.json'],['download-errors','errors.jsonl'],['download-predictions','predictions.jsonl']]){
    $(id).hidden=!downloads[name];if(downloads[name])$(id).href=downloads[name];
  }
  const execution=state.data.execution;
  const timing=state.data.timing;
  $('run-timing').hidden=!timing;
  if(timing){
    $('total-time').textContent=`${timing.total_seconds.toFixed(3)} 秒`;
    $('total-time-note').textContent=timing.prediction_seconds===null?'讀取預測、評分與儲存報告':s?'準備資料、預測、評分與儲存報告':'準備資料、預測與儲存結果';
    $('prediction-time').textContent=timing.prediction_seconds===null?'未執行預測':`${timing.prediction_seconds.toFixed(3)} 秒`;
    $('prediction-time-note').textContent=timing.prediction_seconds===null?'本次只評分上傳的預測檔':execution?.limit==='2gb'?'包含容器啟動、預測與容器清理':execution?'包含啟動、載入與預測輸出':'執行本機 Baseline 函式';
  }
  $('output-details').hidden=!execution;
  if(execution)$('output-details').textContent=`儲存位置：${execution.output_path} · ${execution.limit==='2gb'?'2 GB / 禁止 swap':'本機未限制記憶體'}`;
  $('score-charts').hidden=!s;
  if(!s){
    $('metrics').innerHTML=`<div class="metric-card"><div class="metric-name">預測完成</div><div class="metric-value">${execution.count}<small> 筆</small></div><div class="metric-desc">無標準答案，未計算得分</div></div>`;
    $('validation').hidden=true;renderErrors();return;
  }
  const cards=[['加權總分',s.total,'四欄加權 · 0～1 分',true],['分類 macro-F1',s.metrics.category,'五類平均 F1 · 權重 0.4',false,true],['device',s.metrics.device,'accuracy · 權重 0.2'],['urgency',s.metrics.urgency,'macro-F1 · 權重 0.2'],['duplicate',s.metrics.duplicate,'ID F1 · 權重 0.2']];
  $('metrics').innerHTML=cards.map(([name,score,desc,total,precise])=>`<div class="metric-card ${total?'total':''}"><div class="metric-name">${name}<span>${total?'SCORE':''}</span></div><div class="metric-value ${precise?'precise':''}">${total?(score*100).toFixed(2):score.toFixed(precise?6:3)}${total?'<small> / 100</small>':''}</div><div class="metric-desc">${desc}${total?` · ${score.toFixed(6)}`:''}</div><div class="metric-track"><span style="width:${Math.max(0,Math.min(100,score*100))}%"></span></div></div>`).join('');
  const warnings=[];
  if(s.missing_ids.length)warnings.push(`缺少 ${s.missing_ids.length} 筆預測（${s.missing_ids.slice(0,5).join('、')}${s.missing_ids.length>5?'…':''}）`);
  if(s.extra_ids.length)warnings.push(`多餘 ${s.extra_ids.length} 個 ID 不計分（${s.extra_ids.slice(0,5).join('、')}${s.extra_ids.length>5?'…':''}）`);
  if(Object.keys(s.invalid_predictions).length)warnings.push(`${Object.keys(s.invalid_predictions).length} 筆無效預測`);
  if(s.suggestion_warning_ids.length)warnings.push(`${s.suggestion_warning_ids.length} 筆缺少處置建議（不計分）`);
  $('validation').hidden=!warnings.length;$('validation').textContent=warnings.join('；');
  const max=Math.max(...Object.values(s.wrong_field_counts),1);
  $('error-bars').innerHTML=fields.map(field=>`<button class="bar-row" data-filter="${field}" aria-label="篩選 ${names[field]} 錯題"><span class="bar-label">${field}</span><span class="bar-track"><span style="width:${s.wrong_field_counts[field]/max*100}%"></span></span><span class="bar-count">${s.wrong_field_counts[field]}</span></button>`).join('');
  document.querySelectorAll('[data-filter]').forEach(el=>el.addEventListener('click',()=>{$('field-filter').value=el.dataset.filter;state.page=0;renderErrors();$('field-filter').scrollIntoView({behavior:'smooth',block:'center'});}));
  renderMatrix();renderErrors();
}
function renderMatrix(){
  const classes=Object.keys(state.data.summary.per_class.category), columns=[...classes,'未輸出'];
  const matrix=classes.map(()=>columns.map(()=>0));
  classes.forEach((c,i)=>{matrix[i][i]=state.data.summary.per_class.category[c].support;});
  state.data.errors.forEach(e=>{if(!e.differences.category || !classes.includes(e.gold.category))return;const r=classes.indexOf(e.gold.category);let c=classes.indexOf(e.differences.category.predicted);if(c<0)c=classes.length;matrix[r][r]--;matrix[r][c]++;});
  const max=Math.max(...matrix.flat(),1);
  $('matrix').innerHTML=`<table class="matrix"><thead><tr><th></th>${columns.map(c=>`<th>${c}</th>`).join('')}</tr></thead><tbody>${classes.map((c,r)=>`<tr><th>${c}</th>${columns.map((_,i)=>`<td class="${r===i?'diagonal':'off'}" style="background:${r===i?`rgba(105,164,117,${.07+matrix[r][i]/max*.5})`:`rgba(210,155,100,${.04+matrix[r][i]/max*.4})`}" title="正解 ${c} → 預測 ${columns[i]}：${matrix[r][i]} 筆">${matrix[r][i]||'·'}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}
function renderErrors(){
  if(!state.data)return;
  const query=$('error-search').value.trim().toLowerCase(),field=$('field-filter').value;
  const source=$('result-filter').value==='all'?(state.data.records||state.data.errors):state.data.errors;
  const filtered=source.filter(e=>(!field||e.wrong_fields.includes(field))&&(!query||`${e.ticket_id} ${e.raw_text} ${e.reporter}`.toLowerCase().includes(query)));
  const pages=Math.max(1,Math.ceil(filtered.length/pageSize));state.page=Math.min(state.page,pages-1);
  $('error-count').textContent=state.data.summary?`${state.data.errors.length} / ${state.data.summary.gold_count} 筆有錯`:`${state.data.execution.count} 筆 · 未評分`;
  const rows=filtered.slice(state.page*pageSize,(state.page+1)*pageSize);
  $('error-rows').innerHTML=rows.length?rows.map(e=>`<tr><td class="ticket-id">${esc(e.ticket_id)}</td><td><div class="raw-preview">${esc((e.raw_text||'').slice(0,90))}${(e.raw_text||'').length>90?'…':''}</div></td><td><div class="pills">${e.wrong_fields.length?e.wrong_fields.map(f=>`<span class="pill ${f}">${names[f]}</span>`).join(''):`<span class="pill correct">${state.data.summary?'一致':'未評分'}</span>`}</div></td><td><button class="detail-button" data-detail="${esc(e.ticket_id)}">查看差異 ↗</button></td></tr>`).join(''):'<tr><td colspan="4" class="muted">沒有符合條件的判斷結果。</td></tr>';
  $('page-info').textContent=`${filtered.length} 筆符合 · 第 ${state.page+1} / ${pages} 頁`;$('prev').disabled=state.page===0;$('next').disabled=state.page>=pages-1;
  document.querySelectorAll('[data-detail]').forEach(el=>el.addEventListener('click',()=>showDetail(el.dataset.detail)));
}
['error-search','field-filter','result-filter'].forEach(id=>$(id).addEventListener(id==='error-search'?'input':'change',()=>{state.page=0;renderErrors();}));
$('prev').addEventListener('click',()=>{state.page--;renderErrors();});$('next').addEventListener('click',()=>{state.page++;renderErrors();});
function showDetail(id){
  const e=(state.data.records||state.data.errors).find(error=>error.ticket_id===id);if(!e)return;
  $('detail-title').textContent=e.ticket_id;
  $('detail-content').innerHTML=`<p class="provenance">${esc(e.source_file)} : ${e.source_line}</p><div class="ticket-meta"><span>${esc(e.reporter)}</span><span>${esc(e.created_at)}</span></div><div class="raw-text">${esc(e.raw_text)}</div>${e.validation_errors.length?`<div class="message error">${e.validation_errors.map(esc).join('<br>')}</div>`:''}<table class="compare-table"><thead><tr><th>欄位</th><th>標準答案</th><th>本次預測</th><th>判讀</th></tr></thead><tbody>${fields.map(f=>`<tr class="${e.differences[f]?'wrong':''}"><td>${esc(f)}</td><td>${e.gold?linkedValue(f,e.gold[f]):'未提供'}</td><td>${e.prediction?linkedValue(f,e.prediction[f]):'缺少整筆預測'}</td><td class="reason">${e.differences[f]?esc(reasons[e.differences[f].reason]||e.differences[f].reason):!e.gold?'未評分':f==='category'&&e.gold[f]===null?'不納入分類 F1':'一致'}</td></tr>`).join('')}</tbody></table><p class="detail-note">處置建議：${esc(e.prediction?.suggestion||'未提供')}</p><p class="detail-note">category 的標準答案為 null 時不計入分類 F1；設備棄答需 device 與 category 同時為 null。點擊重複工單編號可查原文。</p>`;
  bindTicketLinks($('detail-content'));$('detail-dialog').showModal();
}
function linkedValue(field,value){return field==='duplicate_of'&&typeof value==='string'&&value?`<button class="link-button" data-ticket="${esc(value)}">${esc(value)}</button>`:formatValue(value);}
$('close-detail').addEventListener('click',()=>$('detail-dialog').close());$('detail-dialog').addEventListener('click',e=>{if(e.target===$('detail-dialog')){const rect=e.target.getBoundingClientRect();if(e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom)e.target.close();}});
function deviceName(id){return state.devices.find(d=>d.device_id===id)?.name;}
function bindTicketLinks(container){container.querySelectorAll('[data-ticket]').forEach(el=>el.addEventListener('click',()=>{if(state.data?.records?.some(r=>r.ticket_id===el.dataset.ticket)){showDetail(el.dataset.ticket);return;}if($('detail-dialog').open)$('detail-dialog').close();navigate('lookup');$('ticket-query').value=el.dataset.ticket;lookup();}));}
function ticketCard(match){const r=match.record;const source=match.source_file.split('/').pop();return `<article class="panel ticket-card"><div class="ticket-card-head"><h2>${esc(r.ticket_id)}</h2><span class="tag">${esc(source)}</span></div><p class="provenance">${esc(match.source_file)} : ${match.source_line}</p><div class="ticket-meta"><span>回報人 ${esc(r.reporter)}</span><span>${esc(r.created_at)}</span>${r.status?`<span>狀態 ${esc(r.status)}</span>`:''}</div><div class="raw-text">${esc(r.raw_text)}</div>${fields.some(f=>f in r)?`<div class="label-list">${fields.filter(f=>f in r).map(f=>`<div class="label-item"><small>${f}</small>${linkedValue(f,r[f])}${f==='device_id'&&deviceName(r[f])?` · ${esc(deviceName(r[f]))}`:''}</div>`).join('')}</div>`:'<p class="detail-note">此資料來源未提供四欄標準答案。</p>'}<details class="raw-json"><summary>查看完整 JSON</summary><pre>${esc(JSON.stringify(r,null,2))}</pre></details></article>`;}
async function lookup(){
  const ids=$('ticket-query').value.trim().split(/[\s,，]+/).filter(Boolean).join(' ');if(!ids)return;
  $('lookup-button').disabled=true;message('lookup-status','正在查詢工單…');
  try{const data=await api(`/api/lookup?id=${encodeURIComponent(ids)}`);$('lookup-results').innerHTML=Object.entries(data.results).map(([id,matches])=>matches.length?matches.map(ticketCard).join(''):`<article class="panel no-match"><h2>${esc(id)} · 查無資料</h2><p>請確認工單編號。查詢採精確比對，包含大小寫與前置零。</p></article>`).join('');bindTicketLinks($('lookup-results'));const count=Object.values(data.results).reduce((sum,m)=>sum+m.length,0);message('lookup-status',`查詢完成 · 找到 ${count} 筆資料`);}
  catch(error){message('lookup-status',error.message,true);}finally{$('lookup-button').disabled=false;}
}
$('lookup-form').addEventListener('submit',e=>{e.preventDefault();lookup();});bindTicketLinks(document.querySelector('.quick-queries'));
api('/api/info').then(info=>{state.devices=info.devices;for(const s of info.sources){for(const id of ['test-dataset','gold-source']){const option=$(id).querySelector(`option[value="${s.name}"]`);if(option)option.disabled=s.available===false;}}if(info.default_output_dir)$('output-dir').value=info.default_output_dir;$('source-counts').innerHTML=info.sources.map(s=>`<span>${esc(s.name)} <b>${s.available===false?'未提供':s.count===null?'僅供驗證':s.count.toLocaleString()+' 筆'}</b></span>`).join('');}).catch(error=>message('lookup-status',error.message,true));

// Training is a persisted backend job; polling refreshes the training page.
let trainingTimer=null, trainingJobs=[], trainingStarting=false;
const jobStates={queued:'等待中',running:'訓練中',succeeded:'完成',failed:'失敗',interrupted:'已中斷'};
const trainingNames={'bge-finetune':'BGE 聯合微調比較','bge-frozen':'凍結 BGE 四候選',tfidf:'TF-IDF 四候選'};
function metricNumber(value){return typeof value==='number'?value.toFixed(6):'—';}
function renderTraining(job){
  const epochs=job.events.filter(e=>e.event==='epoch');
  const results=job.comparison?.results||job.events.filter(e=>e.event==='baseline');
  const active=['queued','running'].includes(job.state);
  $('start-training').disabled=trainingStarting||trainingJobs.some(j=>['queued','running'].includes(j.state));
  const progress=job.progress||{percent:job.state==='succeeded'?100:0,determinate:job.state==='succeeded'};
  if(progress.determinate||!active)$('training-progress').value=progress.percent;else $('training-progress').removeAttribute('value');
  $('training-progress-value').textContent=`${jobStates[job.state]}${progress.determinate||!active?' · '+Math.floor(progress.percent)+'%':''}`;
  $('training-progress-label').textContent=progress.label||job.message;
  const models=job.state==='succeeded'?(results.length?results.map(r=>({name:r.variant,path:r.model_path,method:r.method||(['bge-lr','bge-svc'].includes(r.variant)?r.variant:'bge-finetuned')})):(job.config.kind==='tfidf'?['tfidf-lr','tfidf-svc']:['bge-lr','bge-svc']).map(method=>({name:method,method,path:`${job.directory}/models/${method}.joblib`}))):[];
  $('training-results').innerHTML=`<p><strong>${esc(jobStates[job.state]||job.state)}</strong> · ${esc(job.message)}${typeof job.elapsed_seconds==='number'?` · ${job.elapsed_seconds.toFixed(1)} 秒`:''}</p><p class="provenance">${esc(job.directory)}<br>來源：${esc(job.config.source_name)} · ${job.config.count} 筆 · ${esc(trainingNames[job.config.kind])} · ${esc(job.config.backend||'cpu')}</p>${job.config.linear_settings?`<p class="detail-note">本次 LR／SVC 參數：${esc(Object.entries(job.config.linear_settings).map(([key,value])=>`${key}=${value}`).join('、'))}</p>`:''}${results.length?`<h4>相同 history 驗證段的比較</h4><div class="table-scroll"><table class="compare-table"><thead><tr><th>方法</th><th>文字分類 F1</th><th>六類 F1（選型）</th><th>null 召回</th><th>四欄分類 F1</th><th>設備正確率</th><th>急迫性 F1</th><th>重複 F1</th><th>四欄總分</th><th>最佳 epoch</th></tr></thead><tbody>${results.map(r=>`<tr><td>${esc(r.variant)}</td><td>${metricNumber(r.validation.category_macro_f1)}</td><td>${metricNumber(r.validation.six_class_macro_f1)}</td><td>${metricNumber(r.validation.unknown_recall)}</td><td>${metricNumber(r.pipeline_metrics?.category)}</td><td>${metricNumber(r.pipeline_metrics?.device)}</td><td>${metricNumber(r.pipeline_metrics?.urgency)}</td><td>${metricNumber(r.pipeline_metrics?.duplicate)}</td><td>${metricNumber(r.pipeline_total)}</td><td>${r.best_epoch||'—'}</td></tr>`).join('')}</tbody></table></div><p class="detail-note">${job.comparison?.refit_full_history?'表中為 train-only 選型驗證成績；保存模型已用完整 history 重訓，權重不同，不可把 history 回測當成獨立測試。':'驗證段同時用於選 epoch，因此是選型驗證成績，不是獨立測試；保存最佳 train-only checkpoint，不以完整 history 重訓。'} 未自動替換預設模型。${esc(job.comparison?.provenance||'')}</p>`:''}${epochs.length?`<h4>逐 epoch 訓練／驗證</h4><div class="table-scroll"><table class="compare-table"><thead><tr><th>方法／epoch</th><th>train loss</th><th>訓練六類 F1</th><th>驗證六類 F1</th><th>驗證分類 F1</th></tr></thead><tbody>${epochs.map(e=>`<tr><td>${esc(e.variant)} / ${e.epoch}</td><td>${e.train_loss.toFixed(4)}</td><td>${metricNumber(e.train.six_class_macro_f1)}</td><td>${metricNumber(e.validation.six_class_macro_f1)}</td><td>${metricNumber(e.validation.category_macro_f1)}</td></tr>`).join('')}</tbody></table></div>`:''}${models.length?`<h4>使用已保存的模型</h4><div class="training-models">${models.map((m,i)=>`<button class="button secondary small" data-trained-model="${i}">${esc(m.name)} → 帶入預測</button>`).join('')}</div>`:''}<details><summary>設定與最近事件（完整紀錄保存在本機）</summary><pre class="training-log">${esc(JSON.stringify({settings:job.config.kind==='bge-finetune'?job.config.settings:job.config.linear_settings||'舊紀錄：使用當時固定的預設配方',modal_settings:job.config.modal_settings,events:job.events},null,2))}</pre></details>`;
  document.querySelectorAll('[data-trained-model]').forEach(el=>el.addEventListener('click',()=>{const model=models[Number(el.dataset.trainedModel)];$('test-method').value=model.method;$('model-path').value=model.path;navigate('evaluate');$('experiment-form').scrollIntoView({behavior:'smooth',block:'start'});}));
  if(active)message('training-status','背景訓練中；切換頁面不會停止訓練。');
}
async function refreshTraining(preferred){
  clearTimeout(trainingTimer);
  try{
    const data=await api('/api/training');trainingJobs=data.jobs;$('start-training').disabled=trainingStarting||trainingJobs.some(j=>['queued','running'].includes(j.state));
    const selected=preferred||$('training-jobs').value||trainingJobs[0]?.job_id;
    $('training-jobs').innerHTML=trainingJobs.length?trainingJobs.map(j=>`<option value="${esc(j.job_id)}">${esc(j.job_id)} · ${esc(trainingNames[j.config.kind])} · ${esc(jobStates[j.state])}</option>`).join(''):'<option value="">尚無訓練紀錄</option>';
    if(trainingJobs.some(j=>j.job_id===selected))$('training-jobs').value=selected;
    const job=trainingJobs.find(j=>j.job_id===$('training-jobs').value);
    if(job)renderTraining(job);else{$('training-results').textContent='開始訓練後，這裡會顯示進度、比較結果與模型位置。';$('start-training').disabled=trainingStarting||trainingJobs.some(j=>['queued','running'].includes(j.state));}
    if(job&&!['queued','running'].includes(job.state))message('training-status',job.message,job.state!=='succeeded');
  }catch(error){message('training-status',error.message,true);}
  if(!$('page-training').hidden)trainingTimer=setTimeout(()=>refreshTraining(),2500);
}
$('open-training').addEventListener('click',()=>navigate('training'));
$('refresh-training').addEventListener('click',()=>refreshTraining());
$('training-jobs').addEventListener('change',()=>refreshTraining());
$('training-source').addEventListener('change',()=>{$('training-file-label').hidden=$('training-source').value!=='upload';});
$('training-file').addEventListener('change',()=>{$('training-file-label').textContent=$('training-file').files[0]?.name||'選擇 history JSONL';});
// LR／SVC parameters; defaults reproduce the previous fixed recipe.
const linearDefaults={'lin-c':'1','lin-class-weight':'balanced','lin-info-c':'1','lin-lr-iter':'2000','lin-svc-iter':'5000','lin-analyzer':'char','lin-ngram-min':'2','lin-ngram-max':'4','lin-min-df':'1','lin-max-features':'0'};
function linearSettings(kind){
  const settings={c:Number($('lin-c').value),class_weight:$('lin-class-weight').value,information_c:Number($('lin-info-c').value),lr_max_iter:Number($('lin-lr-iter').value),svc_max_iter:Number($('lin-svc-iter').value)};
  if(kind==='tfidf'){
    Object.assign(settings,{analyzer:$('lin-analyzer').value,ngram_min:Number($('lin-ngram-min').value),ngram_max:Number($('lin-ngram-max').value),min_df:Number($('lin-min-df').value),max_features:Number($('lin-max-features').value),sublinear_tf:$('lin-sublinear').checked});
    if(settings.ngram_min>settings.ngram_max)throw new Error('n-gram 最短不可大於最長。');
  }
  return settings;
}
$('linear-reset').addEventListener('click',()=>{for(const [id,value] of Object.entries(linearDefaults))$(id).value=value;$('lin-sublinear').checked=true;});
function trainingOptions(){
  const neural=$('training-kind').value==='bge-finetune';
  $('finetune-settings').hidden=!neural;$('finetune-settings').disabled=!neural;
  $('linear-settings').hidden=neural;$('linear-settings').disabled=neural;
  $('tfidf-settings').hidden=$('training-kind').value!=='tfidf';
  for(const option of $('training-backend').options)option.disabled=!neural&&option.value!=='cpu';
  if(!neural)$('training-backend').value='cpu';
  const backend=$('training-backend').value;
  $('training-cloud-label').hidden=backend!=='modal';$('training-cloud').required=backend==='modal';
  $('training-backend-hint').textContent=({cpu:'本機 CPU；既有 LR／SVC 使用 CPU。',gpu:'需要 NVIDIA 驅動與 CUDA 版 PyTorch；不可用時會回報失敗，不會偷偷切回 CPU。',modal:'GPU／CPU／RAM／timeout 讀取 Solution/config/modal_finetune.json。需先安裝 Modal SDK 並登入；只上傳本次選取的 history。'})[backend];
}
$('training-kind').addEventListener('change',trainingOptions);
$('training-backend').addEventListener('change',trainingOptions);
trainingOptions();
$('training-form').addEventListener('submit',async event=>{
  event.preventDefault();trainingStarting=true;$('start-training').disabled=true;
  try{
    const payload={kind:$('training-kind').value,backend:$('training-backend').value,cloud_upload_confirmed:$('training-cloud').checked,source:$('training-source').value,output_dir:$('training-output').value,history_only:$('training-history-only').checked};
    if(payload.kind!=='bge-finetune')payload.linear_settings=linearSettings(payload.kind);
    if(payload.kind==='bge-finetune')payload.settings={epochs:Number($('train-epochs').value),encoder_lr:Number($('train-encoder-lr').value),head_lr:Number($('train-head-lr').value),weight_decay:Number($('train-decay').value),dropout:Number($('train-dropout').value),label_smoothing:Number($('train-smoothing').value)};
    if(payload.source==='upload'){const file=$('training-file').files[0];if(!file)throw new Error('請選擇 history JSONL。');if(file.size>8*1024*1024)throw new Error('history 請小於 8 MB。');payload.history_name=file.name;payload.history_content=await file.text();}
    const job=await api('/api/training',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    message('training-status','已建立訓練工作；模型與紀錄會保存在時間戳資料夾。');await refreshTraining(job.job_id);
  }catch(error){message('training-status',error.message,true);}
  finally{trainingStarting=false;$('start-training').disabled=trainingJobs.some(j=>['queued','running'].includes(j.state));}
});

// Agent evaluations are independent persisted workers, so browser refreshes
// never reset the measured time or terminate a model evaluation.
let agentTimer=null, agentStarting=false, agentRowsKey='';
let patrolItems=[],patrolSource={},patrolIndex=0,patrolRenderKey='';
const agentKinds={history:'智慧問答 · history',synthetic:'智慧問答 · 合成測試',patrol:'主動巡檢 · 合成契約測試','patrol-tickets':'主動巡檢 · 完整工單'};
const agentStates={queued:'等待中',running:'測試中',completed:'完成',failed:'執行失敗',interrupted:'已中斷'};
function agentSeconds(value){return typeof value==='number'?`${value.toFixed(3)} 秒`:'—';}
function selectPatrol(index){
  if(!patrolItems.length)return;
  patrolIndex=Math.max(0,Math.min(index,patrolItems.length-1));
  const item=patrolItems[patrolIndex],record=item.record;
  const priority=({high:'高',medium:'中',low:'低'})[item.priority]||'未提供';
  $('patrol-detail').innerHTML=`<div class="ticket-card-head"><h2>${esc(item.ticket_id)}</h2><span class="pill ${item.priority==='high'?'patrol-high':''}">優先程度：${esc(priority)}</span></div><p class="provenance">模型排序第 ${patrolIndex+1} 名${record?` · 來源第 ${esc(item.record_index)} / ${esc(patrolSource.count)} 筆 · JSONL 第 ${esc(item.source_line)} 行`:''}</p>${record?`<div class="ticket-meta"><span>回報人：${esc(record.reporter)}</span><span>回報時間：${esc(record.created_at)}</span></div><h3>工單原文</h3><div class="raw-text">${esc(record.raw_text)}</div>`:'<p class="detail-note">舊報告未保存原始工單與行號，無法補出可靠對應。重新執行可保存來源快照與原文。</p>'}<h3>優先處理理由</h3><p class="patrol-reason">${esc(item.reason)}</p>${record?`<details class="raw-json"><summary>原始輸入四欄 JSON</summary><pre>${esc(JSON.stringify(record,null,2))}</pre></details>`:''}`;
  $('patrol-page').textContent=`第 ${patrolIndex+1} / ${patrolItems.length} 張`;
  $('patrol-prev').disabled=patrolIndex===0;$('patrol-next').disabled=patrolIndex===patrolItems.length-1;
  $('patrol-list').querySelectorAll('[data-patrol-index]').forEach(button=>{
    const active=Number(button.dataset.patrolIndex)===patrolIndex;
    button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));
  });
}
function renderPatrol(job){
  const isPatrol=['patrol','patrol-tickets'].includes(job.kind);
  const items=job.patrol?.selected_tickets||job.cases?.[0]?.actual?.answer||[];
  $('patrol-panel').hidden=!isPatrol||!Array.isArray(items)||!items.length;
  if($('patrol-panel').hidden){patrolRenderKey='';return;}
  const key=`${job.job_id}:${job.state}:${job.completed}:${items.length}:${Boolean(items[0]?.record)}`;
  if(key===patrolRenderKey)return;
  patrolRenderKey=key;patrolItems=items;patrolSource=job.patrol?.source_info||{dataset:'synthetic',count:12};
  const real=patrolSource.dataset==='tickets';
  $('patrol-source').textContent=real?`來源：${patrolSource.file} · 共 ${patrolSource.count} 筆。位置與原文取自本次執行的來源快照；SHA256：${patrolSource.sha256}`:`合成測試 · ${patrolSource.count} 筆；SYN 編號不對應正式 2,000 筆工單。要對照真實資料，請選「主動巡檢 · 完整 tickets 工單」重新執行。`;
  $('patrol-list').innerHTML=items.map((item,index)=>`<button class="patrol-ticket-button" type="button" data-patrol-index="${index}"><span>#${index+1} ${esc(item.ticket_id)}</span><small>${esc(({high:'高優先',medium:'中優先',low:'低優先'})[item.priority]||'未提供')}</small></button>`).join('');
  $('patrol-list').querySelectorAll('[data-patrol-index]').forEach(button=>button.addEventListener('click',()=>selectPatrol(Number(button.dataset.patrolIndex))));
  selectPatrol(0);
}
function renderAgent(job){
  $('agent-results').hidden=false;$('agent-empty').hidden=true;
  const active=['queued','running'].includes(job.state), rows=job.cases||[],isPatrol=['patrol','patrol-tickets'].includes(job.kind);
  const total=job.timing?.total_seconds;
  const maximum=rows.length?Math.max(...rows.map(row=>row.elapsed_s)):null;
  $('agent-run-title').textContent=`${agentKinds[job.kind]} · ${agentStates[job.state]}`;
  $('agent-progress').textContent=`已完成 ${job.completed} / ${job.total} · CPU ${job.threads} threads · 紀錄 ${job.job_id}`;
  $('agent-download').hidden=!job.report_url;if(job.report_url)$('agent-download').href=job.report_url;
  const cards=[['總耗時',agentSeconds(active?job.elapsed_seconds:total),active?'進行中，完成後保存精確總耗時':'含資料準備、逐題執行與報告儲存'],['通過題數',`${job.passed} / ${job.completed}`,isPatrol?'契約檢查，不是排序準確率':`共 ${job.total} 題；未完成題目不列入分母`],['逐題耗時合計',agentSeconds(job.timing?.test_seconds),'每題含程序啟動與模型載入'],['最長單題',agentSeconds(maximum),isPatrol?'巡檢上限 120 秒':'問答上限 30 秒']];
  $('agent-metrics').innerHTML=cards.map(([title,value,note])=>`<div class="metric-card"><div class="metric-name">${esc(title)}</div><div class="metric-value precise">${esc(value)}</div><div class="metric-desc">${esc(note)}</div></div>`).join('');
  const rowsKey=`${job.job_id}:${job.completed}:${job.state}`;
  if(rowsKey!==agentRowsKey){$('agent-rows').innerHTML=rows.length?rows.map(row=>{
    const actual=row.actual?.answer, brief=valueText(actual), error=row.error||(row.exit_code&&row.exit_code!==0?'程序未成功結束':row.elapsed_s>(isPatrol?120:30)?'超過時間限制':!row.passed?'答案、型別或引用未通過檢查':'');
    return `<tr><td><div class="case-id">${esc(row.id)}</div>${esc(row.question||row.id)}<details><summary>完整輸出與執行紀錄</summary><pre>${esc(JSON.stringify({expected:row.expected,rationale:row.rationale,category:row.category,expected_evidence:row.expected_evidence,allowed_tools:row.allowed_tools,actual:row.actual,error:row.error,exit_code:row.exit_code,trace:row.trace},null,2))}</pre></details></td><td><span class="pill ${row.passed?'correct':''}">${row.passed?'通過':'未通過'}</span>${error?`<p class="detail-note">${esc(error)}</p>`:''}</td><td>${formatValue(row.expected)}<p class="detail-note"><strong>設計理由：</strong>${esc(row.rationale||'此紀錄未保存設計理由；重新執行新版測試可保存。')}</p></td><td>${esc(brief.length>180?brief.slice(0,180)+'…':brief)}</td><td class="case-time">${agentSeconds(row.elapsed_s)}</td></tr>`;
  }).join(''):'<tr><td colspan="5" class="muted">等待第一題完成；每題重新啟動並載入模型。</td></tr>';agentRowsKey=rowsKey;}
  renderPatrol(job);
  message('agent-status',job.message,['failed','interrupted'].includes(job.state));
}
async function refreshAgent(preferred){
  clearTimeout(agentTimer);
  try{
    const data=await api('/api/agent/jobs');
    const selected=preferred||$('agent-jobs').value||data.jobs[0]?.job_id;
    $('agent-jobs').innerHTML=data.jobs.length?data.jobs.map(job=>`<option value="${esc(job.job_id)}">${esc(job.job_id)} · ${esc(agentKinds[job.kind])} · ${esc(agentStates[job.state])} · ${job.passed}/${job.completed}</option>`).join(''):'<option value="">尚無測試紀錄</option>';
    if(data.jobs.some(job=>job.job_id===selected))$('agent-jobs').value=selected;
    $('agent-start').disabled=agentStarting||!data.availability.ready||data.jobs.some(job=>['queued','running'].includes(job.state));
    $('agent-availability').textContent=data.availability.ready?'本機 Qwen3-1.7B Q4 與 CPU runtime 已就緒。測試期間不下載模型。':'缺少本機模型或 runtime。Windows 請先執行 python agent/setup.py；Linux/WSL 需安裝原生 CPU llama-server。';
    if($('agent-jobs').value)renderAgent(await api(`/api/agent/jobs?id=${encodeURIComponent($('agent-jobs').value)}`));
  }catch(error){message('agent-status',error.message,true);}
  if(!$('page-agent').hidden)agentTimer=setTimeout(()=>refreshAgent(),2000);
}
$('agent-form').addEventListener('submit',async event=>{
  event.preventDefault();agentStarting=true;$('agent-start').disabled=true;
  try{
    const job=await api('/api/agent/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind:$('agent-kind').value,threads:Number($('agent-threads').value)})});
    await refreshAgent(job.job_id);
  }catch(error){message('agent-status',error.message,true);}
  finally{agentStarting=false;}
});
$('agent-refresh').addEventListener('click',()=>refreshAgent());
$('agent-jobs').addEventListener('change',()=>refreshAgent());
$('patrol-prev').addEventListener('click',()=>selectPatrol(patrolIndex-1));
$('patrol-next').addEventListener('click',()=>selectPatrol(patrolIndex+1));
// Run every method on one dataset as a background job. Status polling is
// lock-free on the server, so the table fills in as each method finishes.
let batchTimer=null, batchJob=null, batchWatching=false;
const batchStates={queued:'等待中',running:'執行中',succeeded:'完成',failed:'失敗',skipped:'略過'};
const batchKeys=['category','device','urgency','duplicate'];
function batchControls(disabled){document.querySelectorAll('.setup input,.setup select,.setup button,#baseline').forEach(el=>el.disabled=disabled);}
function renderBatch(job){
  batchJob=job||null;$('batch-panel').hidden=!job;if(!job)return;
  const items=job.items, active=job.state==='running';
  const done=items.filter(i=>!['queued','running'].includes(i.state)).length;
  const succeeded=items.filter(i=>i.state==='succeeded'), scored=succeeded.filter(i=>typeof i.total==='number');
  const ranked=[...scored].sort((a,b)=>b.total-a.total);
  const best={total:Math.max(...scored.map(i=>i.total))};batchKeys.forEach(k=>best[k]=Math.max(...scored.map(i=>i.metrics[k])));
  const fastest=Math.min(...succeeded.map(i=>i.timing.prediction_seconds));
  // Keep the execution order while running; rank by total once finished.
  const order=active?items:[...ranked,...items.filter(i=>!ranked.includes(i))];
  const running=items.find(i=>i.state==='running');
  $('batch-tag').textContent=`${job.dataset} · ${job.limit==='2gb'?'2 GB／禁止 swap':'本機'}`;
  $('batch-progress').textContent=`${active?'執行中':'已完成'} ${done} / ${items.length} 個方法 · 已耗時 ${job.elapsed_seconds.toFixed(1)} 秒${running?` · 目前：${running.name}`:''}${!active&&ranked.length?` · 最高分：${ranked[0].name}（${ranked[0].total.toFixed(6)}）`:''}${!active&&succeeded.length&&!scored.length?' · 資料沒有標準答案，未評分':''}`;
  const cell=(value,top)=>typeof value==='number'?`<td class="${scored.length>1&&value===top?'best':''}">${value.toFixed(6)}</td>`:'<td>—</td>';
  $('batch-rows').innerHTML=order.map(i=>{
    const rank=ranked.indexOf(i), status=`<span class="pill ${i.state==='succeeded'?'correct':esc(i.state)}">${esc(batchStates[i.state]||i.state)}</span>`;
    const model=i.model_label?`<small class="comparison-meta batch-model-label" title="${esc(i.model_path||'')}">模型：${esc(i.model_label)}</small>`:'';
    if(i.state!=='succeeded')return `<tr><td class="batch-rank">—</td><td>${esc(i.name)}<small class="comparison-meta">${esc(i.method)}</small>${model}</td><td>${status}</td><td colspan="8" class="${i.error?'batch-error':'muted'}">${esc(i.error||(i.state==='running'?'預測與評分中…':'等待前面的方法完成'))}</td></tr>`;
    const seconds=i.timing.prediction_seconds;
    const scores=i.total===null?'<td>未評分</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td>':cell(i.total,best.total)+batchKeys.map(k=>cell(i.metrics[k],best[k])).join('')+`<td>${esc(i.error_count)}</td>`;
    return `<tr class="${rank===0&&scored.length>1?'batch-best':''}"><td class="batch-rank">${rank>=0?'#'+(rank+1):'—'}</td><td>${esc(i.name)}<small class="comparison-meta">${esc(i.method)}</small>${model}</td><td>${status}</td>${scores}<td class="${succeeded.length>1&&seconds===fastest?'best':''}">${typeof seconds==='number'?seconds.toFixed(3):'—'}</td><td><button class="detail-button" type="button" data-batch-method="${esc(i.method)}">查看詳情 ↗</button></td></tr>`;
  }).join('');
  document.querySelectorAll('[data-batch-method]').forEach(el=>el.addEventListener('click',()=>showBatchResult(el.dataset.batchMethod)));
}
async function refreshBatch(jobId){
  clearTimeout(batchTimer);
  try{
    const {job}=await api(`/api/run-all${jobId?`?id=${encodeURIComponent(jobId)}`:''}`);
    renderBatch(job);
    if(job?.state==='running'){batchWatching=true;batchControls(true);batchTimer=setTimeout(()=>refreshBatch(job.job_id),1500);return;}
    if(batchWatching&&job){
      batchWatching=false;batchControls(false);refreshExperiments();
      const ok=job.items.filter(i=>i.state==='succeeded').length, failed=job.items.filter(i=>i.state==='failed').length;
      message('evaluation-status',`全部方法執行完畢 · 成功 ${ok} 個${failed?`、失敗 ${failed} 個（原因見比較表）`:''} · 總耗時 ${job.elapsed_seconds.toFixed(3)} 秒`,failed>0&&!ok);
    }
  }catch(error){batchWatching=false;batchControls(false);message('evaluation-status',error.message,true);}
}
// Per-method model choice for the batch run: latest training, a specific run, or the default location.
let batchModelsLoading=false;
async function refreshBatchModels(){
  if(batchModelsLoading)return;batchModelsLoading=true;
  try{
    const data=await api('/api/run-all/models');
    document.querySelectorAll('[data-batch-model]').forEach(select=>{
      const method=select.dataset.batchModel, items=data.choices[method]||[], previous=select.value;
      const latest=items.length?`最新一次訓練（目前：${items[0].label}）`:`最新一次訓練（尚無紀錄，會改用預設位置）`;
      select.innerHTML=`<option value="latest">${esc(latest)}</option>${items.map(item=>`<option value="${esc(item.path)}">${esc(item.label)}</option>`).join('')}<option value="default">預設位置 · ${esc(data.defaults[method])}</option>`;
      select.value=[...select.options].some(option=>option.value===previous)?previous:'latest';
      select.title=select.options[select.selectedIndex]?.textContent||'';
    });
  }catch(error){$('batch-models-note').textContent=error.message;}
  finally{batchModelsLoading=false;}
}
document.querySelectorAll('[data-batch-model]').forEach(select=>select.addEventListener('change',()=>{select.title=select.options[select.selectedIndex]?.textContent||'';}));
$('batch-models-refresh').addEventListener('click',event=>{event.preventDefault();refreshBatchModels();});
refreshBatchModels();
async function showBatchResult(method){
  if(!batchJob)return;
  try{
    const result=await api(`/api/run-all?id=${encodeURIComponent(batchJob.job_id)}&method=${encodeURIComponent(method)}`);
    acceptResult(result);
    message('evaluation-status',`已載入 ${batchJob.items.find(i=>i.method===method)?.name||method} 的詳細結果${result.summary?' · '+scoreText(result.summary):''}\n預測檔：${result.execution.output_path}`);
    $('results').scrollIntoView({behavior:'smooth',block:'start'});
  }catch(error){message('evaluation-status',error.message,true);}
}
$('run-all').addEventListener('click',async()=>{
  batchControls(true);
  try{
    const payload={dataset:$('test-dataset').value,limit:$('test-limit').value,output_dir:$('output-dir').value,models:{}};
    document.querySelectorAll('[data-batch-model]').forEach(select=>{payload.models[select.dataset.batchModel]=select.value||'latest';});
    if(payload.dataset==='custom'){
      const file=$('test-file').files[0];if(!file)throw new Error('請選擇測試資料檔。');
      if(file.size>8*1024*1024)throw new Error('測試資料檔請小於 8 MB。');
      payload.dataset_content=await file.text();payload.dataset_name=file.name;
    }
    const job=await api('/api/run-all',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    message('evaluation-status','已開始依序執行全部方法；完成一個就會更新比較表，可以離開此頁再回來查看。');
    batchWatching=true;renderBatch(job);$('batch-panel').scrollIntoView({behavior:'smooth',block:'start'});
    refreshBatch(job.job_id);
  }catch(error){batchControls(false);message('evaluation-status',error.message,true);}
});
refreshBatch();

// Saved aggregate reports only; selection is independent from the current result.
let comparisonExperiments=[], comparisonSelected=new Set(), comparisonLoading=false;
const comparisonMethodNames={'solution-a':'方案 A',baseline:'Baseline','tfidf-lr':'TF-IDF＋LR','tfidf-svc':'TF-IDF＋SVC','bge-lr':'BGE＋LR','bge-svc':'BGE＋SVC','bge-finetuned':'BGE 神經頭／微調',uploaded:'上傳預測評分'};
function comparisonMethod(row){return comparisonMethodNames[row.method]||row.method;}
function comparisonLimit(row){return ({native:'本機', '2gb':'2 GB／禁止 swap'})[row.limit]||row.limit;}
function comparisonNumber(value){return typeof value==='number'&&Number.isFinite(value)?value.toFixed(6):'—';}
function comparisonTime(value){return typeof value==='number'&&Number.isFinite(value)?value.toFixed(3):'—';}
function filteredExperiments(){const query=$('comparison-search').value.trim().toLowerCase();return comparisonExperiments.filter(row=>[row.label,row.run_id,row.dataset,row.method,comparisonMethod(row),row.model_path,comparisonLimit(row)].join(' ').toLowerCase().includes(query));}
function renderExperimentComparison(){
  const visible=filteredExperiments(), selected=comparisonExperiments.filter(row=>comparisonSelected.has(row.run_id));
  $('comparison-count').textContent=`已選 ${selected.length} 筆 / 共 ${comparisonExperiments.length} 筆`;
  $('comparison-select').disabled=!visible.length;
  $('comparison-clear').disabled=!selected.length;
  $('comparison-options').innerHTML=visible.length?visible.map(row=>`<tr><td><input type="checkbox" id="compare-${esc(row.run_id)}" data-compare-id="${esc(row.run_id)}" aria-label="比較 ${esc(row.label)}" ${comparisonSelected.has(row.run_id)?'checked':''}></td><td><label class="comparison-name" for="compare-${esc(row.run_id)}">${esc(row.label)}</label><small class="comparison-meta">${esc(row.run_id)}</small></td><td>${esc(row.dataset)}<small class="comparison-meta">${row.count===null?'筆數未記錄':esc(row.count)+' 筆'}</small></td><td>${esc(comparisonMethod(row))}<small class="comparison-meta">${esc(comparisonLimit(row))}</small></td><td>${row.total===null?'未評分':comparisonNumber(row.total)}</td></tr>`).join(''):'<tr><td colspan="5" class="muted">沒有符合條件的實驗紀錄。</td></tr>';
  document.querySelectorAll('[data-compare-id]').forEach(input=>input.addEventListener('change',()=>{if(input.checked)comparisonSelected.add(input.dataset.compareId);else comparisonSelected.delete(input.dataset.compareId);renderExperimentComparison();}));
  $('comparison-results').hidden=!selected.length;
  $('comparison-rows').innerHTML=selected.map(row=>`<tr><td><strong>${esc(row.label)}</strong><small class="comparison-meta">${esc(comparisonMethod(row))} · ${esc(comparisonLimit(row))}</small></td><td>${esc(row.dataset)} · ${row.count===null?'筆數未記錄':esc(row.count)+' 筆'}<details><summary>模型與資料識別</summary><div class="comparison-path">${esc(row.model_path||'預設模型／舊紀錄未保存模型路徑')}</div><div class="comparison-path">資料 SHA-256：${esc(row.dataset_sha256||'舊紀錄未保存')}</div></details></td><td class="comparison-total">${row.total===null?'未評分':comparisonNumber(row.total)}</td>${['category','device','urgency','duplicate'].map(key=>`<td>${comparisonNumber(row.metrics[key])}</td>`).join('')}<td>${comparisonTime(row.timing.total_seconds)}</td><td>${comparisonTime(row.timing.prediction_seconds)}</td></tr>`).join('');
  const hashes=new Set(selected.map(row=>row.dataset_sha256).filter(Boolean));
  $('comparison-warning').textContent=!selected.length?'勾選上方實驗後，這裡會顯示並排比較。':selected.length===1?'再勾選一筆即可比較不同實驗。':selected.some(row=>!row.dataset_sha256)?'部分舊紀錄沒有資料雜湊，無法確認是否為同一份資料；請對照來源與筆數，避免將不同資料的分數直接排序。':hashes.size>1?'選取實驗使用不同資料（SHA-256 不同），分數不宜直接作模型優劣比較。':'選取實驗使用相同資料 SHA-256。請同時對照模型與環境；分數為 0～1，耗時依各次執行範圍計算。';
}
async function refreshExperiments(){
  if(comparisonLoading)return;
  comparisonLoading=true;$('comparison-refresh').disabled=true;
  try{const data=await api('/api/experiments');comparisonExperiments=data.experiments;const available=new Set(comparisonExperiments.map(row=>row.run_id));comparisonSelected=new Set([...comparisonSelected].filter(id=>available.has(id)));renderExperimentComparison();$('comparison-status').textContent=`共 ${comparisonExperiments.length} 筆保存紀錄${data.skipped?'；'+data.skipped+' 筆報告不完整或損壞，已略過':''}。未評分或未記錄的指標不以 0 代替。`;}
  catch(error){$('comparison-status').textContent=error.message;}
  finally{comparisonLoading=false;$('comparison-refresh').disabled=false;}
}
$('comparison-search').addEventListener('input',renderExperimentComparison);
$('comparison-refresh').addEventListener('click',refreshExperiments);
$('comparison-select').addEventListener('click',()=>{filteredExperiments().forEach(row=>comparisonSelected.add(row.run_id));renderExperimentComparison();});
$('comparison-clear').addEventListener('click',()=>{comparisonSelected.clear();renderExperimentComparison();});
refreshExperiments();


// 設計試跑：執行 Solution/tests/demos 的試跑程式，依 log 的「=== 段落 ===」分區呈現。
let demoTimer=null, demoCatalog=[], demoStarting=false;
const demoStates={queued:'等待中',running:'執行中',completed:'完成',failed:'失敗',interrupted:'已中斷'};
function parseDemoLog(text){
  const notes=[],sections=[];let current=null;
  for(const line of String(text||'').split('\n')){
    const heading=line.match(/^=== (.*) ===$/);
    if(heading){current={title:heading[1],lines:[]};sections.push(current);continue;}
    if(!current){if(line.trim())notes.push(line);continue;}
    current.lines.push(line);
  }
  sections.forEach(s=>{while(s.lines.length&&!s.lines[s.lines.length-1].trim())s.lines.pop();});
  return {notes,sections};
}
function demoLine(line){return esc(line).replace(/✓/g,'<span class="demo-ok">✓</span>').replace(/✗/g,'<span class="demo-bad">✗</span>').replace(/\b(True)\b/g,'<span class="demo-ok">$1</span>').replace(/(不通過)/g,'<span class="demo-bad">$1</span>');}
function demoRunHtml(run){
  const parsed=parseDemoLog(run.log);
  const seconds=typeof run.seconds==='number'?` · ${run.seconds.toFixed(1)} 秒`:'';
  const exit=run.exit_code===null||run.exit_code===undefined?'':` · exit ${run.exit_code}`;
  const notes=parsed.notes.map(n=>`<p class="${n.startsWith('[略過]')||n.startsWith('[逾時]')||/Error|Traceback/.test(n)?'demo-bad':''}">${esc(n)}</p>`).join('');
  const sections=parsed.sections.map((s,i)=>`<details class="demo-section" ${i<6?'open':''}><summary>${esc(s.title)}</summary><pre>${s.lines.map(demoLine).join('\n')}</pre></details>`).join('');
  const empty=run.state==='queued'?'<p class="muted">等待前面的試跑完成。</p>':run.state==='running'&&!run.log?'<p class="muted">執行中，log 會隨時更新…</p>':'';
  return `<section class="panel demo-run"><div class="demo-run-head"><h2>${esc(run.section)}. ${esc(run.title)}</h2><span class="pill ${run.state==='completed'?'correct':''}">${esc(demoStates[run.state]||run.state)}${esc(seconds)}${esc(exit)}</span></div><code class="demo-command">${esc(run.command)}</code>${notes?`<div class="demo-notes">${notes}</div>`:''}${sections}${empty}${run.log_truncated?'<p class="detail-note">log 過長，只顯示最後 256 KB。</p>':''}<details class="raw-json"><summary>原始 log</summary><pre>${esc(run.log||'')}</pre></details></section>`;
}
function renderDemoJob(job){
  $('demo-empty').hidden=true;
  $('demo-results').innerHTML=job.runs.map(demoRunHtml).join('');
  message('demo-status',`${demoStates[job.state]||job.state} · ${job.message} · 紀錄 ${job.job_id}`,['failed','interrupted'].includes(job.state));
}
function demoSelected(){return demoCatalog.find(d=>d.id===$('demo-id').value);}
function renderDemoOptions(){
  const demo=demoSelected();if(!demo)return;
  $('demo-method').innerHTML=demo.methods.length?demo.methods.map(m=>`<option value="${esc(m.value)}">${esc(m.label)}</option>`).join(''):'<option value="">（此試跑不切換方法）</option>';
  $('demo-method').disabled=!demo.methods.length;
  $('demo-llm').disabled=!demo.llm||!demoCatalog.llmReady;if($('demo-llm').disabled)$('demo-llm').checked=false;
  $('demo-info').innerHTML=`<strong>對應第 ${esc(demo.section)} 段</strong> · <code>${esc(demo.file)}</code><br>${esc(demo.summary)}${demo.focus?`<pre>${esc(demo.focus)}</pre>`:''}${demo.llm&&!demoCatalog.llmReady?'<p class="detail-note">本機沒有 Qwen 模型或 llama-server，LLM 選項停用（python3 install.py --with-agent）。</p>':''}`;
}
async function refreshDemos(preferred){
  clearTimeout(demoTimer);
  let running=false;
  try{
    const data=await api('/api/demos');
    if(!demoCatalog.length){
      demoCatalog=data.catalog;
      $('demo-id').innerHTML=data.catalog.map(d=>`<option value="${esc(d.id)}" ${d.available?'':'disabled'}>${esc(d.section)}. ${esc(d.title)}</option>`).join('');
    }
    demoCatalog.llmReady=data.llm_ready;renderDemoOptions();
    const selected=preferred||$('demo-jobs').value||data.jobs[0]?.job_id;
    $('demo-jobs').innerHTML=data.jobs.length?data.jobs.map(j=>`<option value="${esc(j.job_id)}">${esc(j.job_id)} · ${esc(j.demos.length>1?`全部 ${j.demos.length} 個`:(demoCatalog.find(d=>d.id===j.demos[0])?.title||j.demos[0]))} · ${esc(demoStates[j.state]||j.state)}</option>`).join(''):'<option value="">尚無試跑紀錄</option>';
    if(data.jobs.some(j=>j.job_id===selected))$('demo-jobs').value=selected;
    running=data.jobs.some(j=>['queued','running'].includes(j.state));
    $('demo-start').disabled=$('demo-start-all').disabled=demoStarting||running;
    if($('demo-jobs').value){const job=await api(`/api/demos?id=${encodeURIComponent($('demo-jobs').value)}`);renderDemoJob(job);running=running||['queued','running'].includes(job.state);}
  }catch(error){message('demo-status',error.message,true);}
  if(!$('page-demos').hidden&&running)demoTimer=setTimeout(()=>refreshDemos(),1000);
}
async function startDemo(payload){
  demoStarting=true;$('demo-start').disabled=$('demo-start-all').disabled=true;
  try{const job=await api('/api/demos',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});await refreshDemos(job.job_id);}
  catch(error){message('demo-status',error.message,true);}
  finally{demoStarting=false;}
}
$('demo-id').addEventListener('change',renderDemoOptions);
$('demo-form').addEventListener('submit',event=>{
  event.preventDefault();
  const payload={demos:[$('demo-id').value],llm:$('demo-llm').checked};
  const ticket=$('demo-ticket').value.trim();if(ticket)payload.ticket=ticket;
  if(!$('demo-method').disabled&&$('demo-method').value)payload.method=$('demo-method').value;
  startDemo(payload);
});
$('demo-start-all').addEventListener('click',()=>startDemo({demos:demoCatalog.filter(d=>d.available).map(d=>d.id)}));
$('demo-refresh').addEventListener('click',()=>refreshDemos());
$('demo-jobs').addEventListener('change',()=>refreshDemos($('demo-jobs').value));
if(['agent','lookup','evaluate','training','demos'].includes(location.hash.slice(1)))navigate(location.hash.slice(1));
