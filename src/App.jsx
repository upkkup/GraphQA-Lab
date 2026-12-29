import React, { useMemo, useState } from 'react';
import { Network, Database, Search, Plus, Download, Upload, Trash2, Pencil, X, Sparkles, Table2, CircleHelp, GitBranch, ChevronRight, RotateCcw } from 'lucide-react';

const starter = [
  {id:1,s:'Marie Curie',p:'born_in',o:'Warsaw'},
  {id:2,s:'Marie Curie',p:'field',o:'Physics'},
  {id:3,s:'Marie Curie',p:'field',o:'Chemistry'},
  {id:4,s:'Marie Curie',p:'won',o:'Nobel Prize in Physics'},
  {id:5,s:'Marie Curie',p:'won',o:'Nobel Prize in Chemistry'},
  {id:6,s:'Warsaw',p:'located_in',o:'Poland'},
  {id:7,s:'Pierre Curie',p:'collaborated_with',o:'Marie Curie'},
  {id:8,s:'Poland',p:'part_of',o:'Europe'}
];
const examples = ['Where was Marie Curie born?','Which fields did Marie Curie work in?','Where is Warsaw located?','Who collaborated with Marie Curie?'];
const norm = v => String(v || '').toLowerCase().replace(/[_-]/g,' ').trim();
const tokenize = v => norm(v).replace(/[^a-z0-9 ]/g,' ').split(/\s+/).filter(w=>w.length>1);
const relationLexicon = {born_in:['born','birth','birthplace'],field:['field','fields','work','worked','specialty'],won:['won','award','awards','prize','received'],located_in:['located','location','where','situated'],collaborated_with:['collaborated','collaborate','worked','colleague'],part_of:['part','continent','belongs']};
const softmax = scores => {const m=Math.max(...scores), ex=scores.map(s=>Math.exp(s-m)), sum=ex.reduce((a,b)=>a+b,0)||1; return ex.map(v=>v/sum);};

const TRAIN_TEMPLATES = {born_in:['Where was {s} born?','What is the birthplace of {s}?'],field:['Which fields did {s} work in?','What disciplines are associated with {s}?'],won:['Which awards did {s} win?','What prizes did {s} receive?'],located_in:['Where is {s} located?','What place is {s} in?'],collaborated_with:['Who collaborated with {s}?','Who worked with {s}?'],part_of:['What is {s} part of?','Which region contains {s}?']};
const FEATURE_NAMES=['entity_overlap','relation_lexical','predicate_cue','intent_match','bridge_connectivity'];
function rankFeatures(question,t,triples){
 const q=tokenize(question),qs=new Set(q),stop=new Set(['where','was','were','is','are','the','a','an','in','on','at','of','to','for','did','does','do','which','what','who','when','how','and','or','with','work','worked']);
 const content=q.filter(w=>!stop.has(w)),terms=tokenize(t.s).filter(w=>!stop.has(w));
 const entity=terms.length?terms.filter(w=>content.includes(w)).length/terms.length:0;
 const cues=Object.entries(relationLexicon).filter(([,ws])=>ws.some(w=>tokenize(w).some(x=>qs.has(x)))).map(([p])=>p);
 const intent=qs.has('where')?'location':qs.has('who')?'person':qs.has('when')?'time':(qs.has('which')||qs.has('what'))?'attribute':'general';
 const im={location:['born_in','located_in'],person:['collaborated_with'],attribute:['field','won'],time:[],general:[]};
 return [entity,tokenize(t.p).some(w=>qs.has(w))?1:0,cues.includes(t.p)?1:0,im[intent].includes(t.p)?1:0,Math.min(1,triples.filter(x=>x.o===t.s||x.s===t.o).length/3)];
}
function trainSoftmaxRanker(triples){
 const rows=[];
 for(const [p,templates] of Object.entries(TRAIN_TEMPLATES)){
  const groups={};triples.filter(t=>t.p===p).forEach(t=>(groups[t.s]??=[]).push(t));
  for(const [s,positive] of Object.entries(groups))for(const template of templates){
   const question=template.replaceAll('{s}',s),candidates=triples.filter(t=>t.s===s||t.o===s||t.p===p);
   if(candidates.length>1)rows.push({question,candidates,positive:new Set(positive.map(t=>t.id))});
  }
 }
 if(!rows.length)return null;
 let weights=FEATURE_NAMES.map(()=>0),bias=0,loss=0;const epochs=160,lr=.12;
 for(let epoch=0;epoch<epochs;epoch++){
  loss=0;
  for(const row of rows){
   const xs=row.candidates.map(t=>rankFeatures(row.question,t,triples));
   const probs=softmax(xs.map(x=>x.reduce((z,v,i)=>z+v*weights[i],bias)));
   const mass=probs.reduce((z,p,i)=>z+(row.positive.has(row.candidates[i].id)?p:0),0);
   loss-=Math.log(Math.max(mass,1e-9));
   const grad=weights.map((w,j)=>xs.reduce((z,x,i)=>z+x[j]*(probs[i]-(row.positive.has(row.candidates[i].id)?probs[i]/Math.max(mass,1e-9):0)),0)/rows.length);
   weights=weights.map((w,j)=>w-lr*grad[j]);
   bias-=lr*xs.reduce((z,x,i)=>z+(probs[i]-(row.positive.has(row.candidates[i].id)?probs[i]/Math.max(mass,1e-9):0)),0)/rows.length;
  }
 }
 return {weights,bias,featureNames:FEATURE_NAMES,trainingExamples:rows.length,epochs,loss:loss/rows.length,trainingType:'synthetic-template weak supervision'};
}

function rankGraphSubstructures(question, triples, trainedModel=null){
 const q=tokenize(question), qs=new Set(q);
 const stop=new Set(['where','was','were','is','are','the','a','an','in','on','at','of','to','for','did','does','do','which','what','who','when','how','and','or','with','work','worked']);
 const contentTokens=new Set(q.filter(w=>!stop.has(w)));
 const entities=[...new Set(triples.flatMap(t=>[t.s,t.o]))];
 const anchors=entities.map(name=>{const terms=tokenize(name).filter(w=>!stop.has(w));const overlap=terms.filter(w=>contentTokens.has(w)).length;return {name,overlap,total:terms.length};}).filter(x=>x.overlap>=Math.min(2,x.total)&&x.overlap>0).sort((a,b)=>b.overlap-a.overlap);
 const anchorNames=anchors.map(x=>x.name);
 const relationWords=Object.entries(relationLexicon).filter(([,ws])=>ws.some(w=>tokenize(w).some(t=>contentTokens.has(t)))).map(([p])=>p);
 const intent=qs.has('where')?'location':qs.has('who')?'person':qs.has('when')?'time':(qs.has('which')||qs.has('what'))?'attribute':'general';
 const intentRelations={location:['born_in','located_in'],person:['collaborated_with'],attribute:['field','won'],time:[],general:[]};
 const requestedRelations=relationWords.length?relationWords:intentRelations[intent];
 const ranked=triples.map(t=>{
  const sTerms=tokenize(t.s).filter(w=>!stop.has(w)),oTerms=tokenize(t.o).filter(w=>!stop.has(w));
  const entityMatch=sTerms.filter(w=>contentTokens.has(w)).length+oTerms.filter(w=>contentTokens.has(w)).length;
  const relationMatch=requestedRelations.includes(t.p)?1:0;
  const lexical=tokenize([t.s,t.p,t.o].join(' ')).filter(w=>contentTokens.has(w)).length;
  const anchor=(anchorNames.includes(t.s)||anchorNames.includes(t.o))?1:0;
  const intentMatch=intentRelations[intent]?.includes(t.p)?1:0;
  const bridge=triples.filter(x=>(x.o===t.s||x.s===t.o)&&(anchorNames.includes(x.s)||anchorNames.includes(x.o))).length;
  const heuristicScore=entityMatch*2.4+relationMatch*3.2+lexical*.25+anchor*1.5+intentMatch*2.8+Math.min(bridge,2)*.2; const fv=rankFeatures(question,t,triples); const learnedScore=fv.reduce((sum,v,i)=>sum+v*(trainedModel?.weights[i]||0),trainedModel?.bias||0); const score=trainedModel?learnedScore:heuristicScore;
  return {t,score,features:{entityMatch,relationMatch,lexical,bridge,intentMatch}};
 }).filter(x=>trainedModel||x.score>0).sort((a,b)=>b.score-a.score);
 if(!ranked.length)return {candidates:[],subgraph:[],anchors,relationWords,confidence:0,questionNodes:q,phraseNodes:requestedRelations,knowledgeNodes:anchorNames,intent};
 const topScore=ranked[0].score;
 const focused=ranked.filter(x=>x.score>=topScore*.72).slice(0,6);
 const probs=softmax(focused.map(x=>x.score));focused.forEach((x,i)=>x.probability=probs[i]);
 const relationFocused=requestedRelations.length?focused.filter(x=>requestedRelations.includes(x.t.p)):focused; const selected=relationFocused.length?relationFocused:focused; const subgraph=selected.map(x=>x.t);
 return {candidates:selected,subgraph,anchors,relationWords:requestedRelations,confidence:selected[0].probability,questionNodes:q,phraseNodes:requestedRelations,knowledgeNodes:anchorNames,intent};
}
function App(){
 const [triples,setTriples]=useState(starter),[tab,setTab]=useState('graph'),[search,setSearch]=useState('');
 const [graphSearch,setGraphSearch]=useState(''),[graphZoom,setGraphZoom]=useState(1);\n const [trainedModel,setTrainedModel]=useState(null),[trainingNotice,setTrainingNotice]=useState('');
 const [selected,setSelected]=useState(null),[selectedEdge,setSelectedEdge]=useState(null),[showForm,setShowForm]=useState(false);
 const [editing,setEditing]=useState(null),[form,setForm]=useState({s:'',p:'',o:''}),[question,setQuestion]=useState('Where was Marie Curie born?'),[answer,setAnswer]=useState(null),[notice,setNotice]=useState('');
 const nodes=useMemo(()=>Array.from(new Set(triples.flatMap(t=>[t.s,t.o]))),[triples]);
 const visible=useMemo(()=>triples.filter(t=>[t.s,t.p,t.o].some(v=>norm(v).includes(norm(search)))),[triples,search]);
 const graphVisible=useMemo(()=>triples.filter(t=>[t.s,t.p,t.o].some(v=>norm(v).includes(norm(graphSearch)))),[triples,graphSearch]);
 const graphNodeNames=useMemo(()=>Array.from(new Set(graphVisible.flatMap(t=>[t.s,t.o]))),[graphVisible]);
 const graphNodes=useMemo(()=>{const cx=440,cy=245,rx=330,ry=175;return nodes.map((name,i)=>({name,x:cx+rx*Math.cos((2*Math.PI*i/nodes.length)-Math.PI/2),y:cy+ry*Math.sin((2*Math.PI*i/nodes.length)-Math.PI/2)}));},[nodes]);
 const coords=Object.fromEntries(graphNodes.map(n=>[n.name,n]));
 const connected=selected?triples.filter(t=>t.s===selected||t.o===selected):selectedEdge?[triples.find(t=>t.id===selectedEdge)].filter(Boolean):triples;
 const openNew=()=>{setEditing(null);setForm({s:'',p:'',o:''});setShowForm(true);};
 const save=()=>{if(!form.s.trim()||!form.p.trim()||!form.o.trim())return; if(editing){setTriples(ts=>ts.map(t=>t.id===editing?{...t,...form}:t));setNotice('Triple updated. Graph synchronized.');}else{setTriples(ts=>[...ts,{id:Math.max(0,...ts.map(t=>t.id))+1,...form}]);setNotice('Triple added. Graph synchronized.');}setShowForm(false);setEditing(null);};
 const edit=t=>{setEditing(t.id);setForm({s:t.s,p:t.p,o:t.o});setShowForm(true);};
 const remove=id=>{setTriples(ts=>ts.filter(t=>t.id!==id));if(selectedEdge===id)setSelectedEdge(null);setNotice('Triple removed. Graph synchronized.');};
 const exportAs=kind=>{let body='',mime='text/plain',ext=kind;if(kind==='json'){body=JSON.stringify(triples.map(({s,p,o})=>({subject:s,predicate:p,object:o})),null,2);mime='application/json';}else if(kind==='csv'){body='subject,predicate,object\n'+triples.map(t=>[t.s,t.p,t.o].map(v=>'"'+v.replace(/"/g,'""')+'"').join(',')).join('\n');mime='text/csv';}else{body=triples.map(t=>'<'+t.s.replace(/ /g,'_')+'> <'+t.p+'> "'+t.o+'".').join('\n');ext='ttl';mime='text/turtle';}const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([body],{type:mime}));a.download='graphqa-triples.'+ext;a.click();URL.revokeObjectURL(a.href);};
 const ask=()=>{if(!question.trim()){setAnswer({text:'Enter a question to search the knowledge graph.',facts:[]});return;}const result=rankGraphSubstructures(question,triples,trainedModel);if(!result.candidates.length){setAnswer({text:'No matching graph substructure was found. Try an entity name or relationship from the knowledge base.',facts:[],analysis:result});return;}const facts=result.subgraph;const top=result.candidates[0].t;const values=[...new Set(facts.map(t=>t.o))];const answerText=result.intent==='attribute'?'The graph indicates: '+values.join(' and ')+'.':'The graph indicates: '+top.s+' '+top.p.replace(/_/g,' ')+' '+top.o+'.';setAnswer({text:answerText,facts,analysis:result});};
 const trainModel=()=>{const model=trainSoftmaxRanker(triples);if(!model){setTrainingNotice('Add more triples across supported predicates before training.');return;}setTrainedModel(model);setTrainingNotice('Trained '+model.trainingExamples+' weakly labelled examples over '+model.epochs+' epochs.');};\n const loadExample=()=>{setTriples(starter);setTrainedModel(null);setSelected(null);setSelectedEdge(null);setNotice('Example knowledge graph restored.');};
 return <div className="app">
  <header className="topbar"><div className="brand"><div className="brandmark"><Network size={22}/></div><div><b>GraphQA <span>Lab</span></b><small>Knowledge graph question answering</small></div></div><div className="top-actions"><span className="status"><i/> Knowledge base active</span><button className="btn ghost" onClick={()=>exportAs('json')}><Download size={16}/> Export triples</button></div></header>
  <main className="wrap">
   <section className="hero"><div><div className="eyebrow">GRAPH-BASED QUESTION ANSWERING</div><h1>Explore knowledge.<br/><em>Discover connections.</em></h1><p>Build, inspect, and query a structured knowledge graph through subject–predicate–object triples.</p></div><div className="hero-stat"><Network size={25}/><strong>{nodes.length}</strong><span>Entities</span><strong>{triples.length}</strong><span>Triples</span></div></section>
   <section className="workspace">
    <div className="toolbar"><div className="tabs"><button className={tab==='graph'?'active':''} onClick={()=>setTab('graph')}><Network size={16}/> Graph view</button><button className={tab==='triples'?'active':''} onClick={()=>setTab('triples')}><Table2 size={16}/> Triples</button><button className={tab==='qa'?'active':''} onClick={()=>setTab('qa')}><Sparkles size={16}/> Ask knowledge base</button></div><div className="tool-actions"><button className="btn primary" onClick={openNew}><Plus size={16}/> Add triple</button><button className="btn ghost" onClick={()=>exportAs('csv')}><Download size={16}/> CSV</button></div></div>
    {notice&&<div className="notice"><span>{notice}</span><button onClick={()=>setNotice('')}><X size={14}/></button></div>}
    {tab==='graph'&&<div className="graph-layout"><div className="graph-main"><div className="panel-head"><div><h2>Knowledge graph visualization</h2><p>Nodes are entities; directed edges are labeled relationships.</p></div><div className="graph-tools"><div className="searchbox graph-search"><Search size={15}/><input value={graphSearch} onChange={e=>setGraphSearch(e.target.value)} placeholder="Filter graph…" aria-label="Filter graph nodes and relationships"/></div><div className="zoom-tools"><button onClick={()=>setGraphZoom(z=>Math.max(.65,+(z-.15).toFixed(2)))} aria-label="Zoom out">−</button><span>{Math.round(graphZoom*100)}%</span><button onClick={()=>setGraphZoom(z=>Math.min(1.8,+(z+.15).toFixed(2)))} aria-label="Zoom in">+</button><button onClick={()=>{setGraphZoom(1);setGraphSearch("");}} title="Reset graph view"><RotateCcw size={13}/></button></div><div className="legend"><span><i className="dot entity"/> Entity</span><span><i className="line"/> Relationship</span></div></div></div><div className="graph-canvas"><svg viewBox="0 0 880 490" role="img" aria-label="Interactive knowledge graph">
      <g transform={"translate("+(440*(1-graphZoom))+" "+(245*(1-graphZoom))+") scale("+graphZoom+")"}><defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#6684a8"/></marker></defs>
      {graphVisible.map(t=>{const a=coords[t.s],b=coords[t.o];if(!a||!b)return null;const dx=b.x-a.x,dy=b.y-a.y,len=Math.max(1,Math.hypot(dx,dy)),ux=dx/len,uy=dy/len,x1=a.x+ux*34,y1=a.y+uy*34,x2=b.x-ux*39,y2=b.y-uy*39,mx=(x1+x2)/2-uy*13,my=(y1+y2)/2+ux*13;return <g key={t.id} className="edge" onClick={()=>{setSelectedEdge(t.id);setSelected(null);}}><path d={'M '+x1+' '+y1+' Q '+mx+' '+my+' '+x2+' '+y2} markerEnd="url(#arrow)" className={selectedEdge===t.id?'edge-line chosen':'edge-line'}/><rect x={mx-48} y={my-11} width="96" height="22" rx="7" className="edge-label-bg"/><text x={mx} y={my+4} textAnchor="middle" className="edge-label">{t.p.replace(/_/g,' ')}</text><path d={'M '+x1+' '+y1+' Q '+mx+' '+my+' '+x2+' '+y2} className="edge-hit"/></g>;})}
      {graphNodes.filter(n=>graphNodeNames.includes(n.name)).map(n=><g key={n.name} className="node" onClick={()=>{setSelected(n.name);setSelectedEdge(null);}}><circle cx={n.x} cy={n.y} r="34" className={(selected===n.name?'node-circle selected':'node-circle')}/><text x={n.x} y={n.y+4} textAnchor="middle" className="node-label">{n.name.length>16?n.name.slice(0,14)+'…':n.name}</text></g>)}
      </g></svg>{graphVisible.length===0&&<div className="empty">{triples.length===0?"Add a triple to create your knowledge graph.":"No graph facts match this filter."}</div>}</div><div className="graph-foot"><span><b>{graphNodeNames.length}</b> visible nodes</span><span><b>{graphVisible.length}</b> visible edges / triples</span><button className="text-btn" onClick={()=>{setSelected(null);setSelectedEdge(null);setGraphZoom(1);setGraphSearch("");}}><RotateCcw size={14}/> Reset view</button></div></div>
     <aside className="inspector"><div className="inspector-title"><div><span className="eyebrow">INSPECTOR</span><h3>{selected|| (selectedEdge?'Selected relationship':'Graph overview')}</h3></div><button className="icon-btn" onClick={()=>{setSelected(null);setSelectedEdge(null);}}><X size={16}/></button></div>
      {selected?<><div className="type-chip"><span className="dot entity"/> Entity node</div><p className="muted">All triples connected to this entity.</p></>:selectedEdge?<p className="muted">Selected directed relationship and its source triple.</p>:<p className="muted">Select any node or edge in the graph to inspect its facts.</p>}
      <div className="fact-list">{connected.map(t=><div className="fact" key={t.id}><div className="fact-line"><span>{t.s}</span></div><div className="fact-rel"><GitBranch size={13}/>{t.p}</div><div className="fact-line"><ChevronRight size={13}/><span>{t.o}</span></div><div className="fact-actions"><button onClick={()=>edit(t)}><Pencil size={13}/> Edit</button><button onClick={()=>remove(t.id)}><Trash2 size={13}/> Delete</button></div></div>)}{connected.length===0&&<div className="empty-small">No connected triples.</div>}</div>
     </aside></div>}
    {tab==='triples'&&<div className="table-panel"><div className="panel-head"><div><h2>Knowledge base triples</h2><p>Each row represents one subject–predicate–object fact.</p></div><div className="searchbox"><Search size={16}/><input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search entities or relations..."/></div></div><div className="table-wrap"><table><thead><tr><th>Subject</th><th>Predicate / Edge</th><th>Object</th><th>Actions</th></tr></thead><tbody>{visible.map(t=><tr key={t.id}><td><span className="cell-node">{t.s}</span></td><td><span className="predicate"><GitBranch size={13}/>{t.p}</span></td><td><span className="cell-node">{t.o}</span></td><td><div className="row-actions"><button onClick={()=>edit(t)} title="Edit"><Pencil size={15}/></button><button onClick={()=>remove(t.id)} title="Delete"><Trash2 size={15}/></button><button onClick={()=>{setSelectedEdge(t.id);setSelected(null);setTab('graph');}} title="Show in graph"><Network size={15}/></button></div></td></tr>)}</tbody></table>{visible.length===0&&<div className="empty-small">No triples match your search.</div>}</div><div className="table-bottom">{visible.length} of {triples.length} triples <span>RDF-style subject · predicate · object</span></div></div>}
    {tab==='qa'&&<div className="qa-panel"><div className="qa-intro"><div className="qa-icon"><Sparkles size={22}/></div><h2>Ask your knowledge graph</h2><p>Enter a natural-language question to retrieve matching facts from the current graph.</p></div><div className="ranker-controls"><button className="btn ghost" onClick={trainModel}><Sparkles size={15}/> Train supervised ranker</button><span>{trainedModel?"Trained · "+trainedModel.trainingExamples+" examples · "+trainedModel.epochs+" epochs":"Heuristic baseline · model not trained"}</span></div>{trainingNotice&&<div className="notice"><span>{trainingNotice}</span></div>}<div className="question-box"><textarea value={question} onChange={e=>setQuestion(e.target.value)} placeholder="Ask a question about your knowledge base..."/><button className="btn primary" onClick={ask}><Sparkles size={16}/> Find answer</button></div><div className="examples"><span>Try an example</span>{examples.map(q=><button key={q} onClick={()=>{setQuestion(q);setAnswer(null);}}>{q}</button>)}</div>{answer&&<div className="answer-card"><div className="answer-heading"><Sparkles size={17}/> Retrieved answer context</div><p>{answer.text}</p>{answer.facts.map(t=><div className="answer-triple" key={t.id}><b>{t.s}</b><span>{t.p}</span><b>{t.o}</b><button onClick={()=>{setSelectedEdge(t.id);setSelected(null);setTab('graph');}}>View in graph <ChevronRight size={13}/></button></div>)}{answer.analysis&&<div className="qa-analysis"><b>Graph interpretation</b><div><span>Entity anchors</span><strong>{answer.analysis.anchors?.map(x=>x.name).join(', ')||'None'}</strong></div><div><span>Relation cues</span><strong>{answer.analysis.relationWords?.join(', ')||'None explicit'}</strong></div><div><span>Top subgraph ranking score</span><strong>{Math.round((answer.analysis.confidence||0)*100)}%</strong></div><div><span>Q-nodes (question tokens)</span><strong>{answer.analysis.questionNodes?.join(', ')||'—'}</strong></div><div><span>P-nodes (relation phrases)</span><strong>{answer.analysis.phraseNodes?.join(', ')||'—'}</strong></div><div><span>S-nodes (KG entities)</span><strong>{answer.analysis.knowledgeNodes?.join(', ')||'—'}</strong></div><small>{trainedModel?"Trainable linear softmax ranker; features: "+trainedModel.featureNames.join(", ")+".":"Heuristic baseline; train the ranker to fit model weights."} Training uses generated predicate-template weak supervision, not human-annotated gold labels. Scores are not calibrated probabilities.</small></div>}</div>}<div className="method-note"><CircleHelp size={16}/><span>Graph QA compares a heuristic baseline with an optional trainable linear softmax ranker. Training examples are generated from predicate templates and the current graph (weak supervision), not a manually annotated benchmark.</span></div></div>}
   </section>
   <section className="bottom-row"><div className="mini-card"><Database size={18}/><div><b>One shared knowledge base</b><span>Graph, triple table, and QA retrieval use the same data.</span></div></div><div className="mini-card"><Download size={18}/><div><b>Export your graph</b><span>Download triples as JSON, CSV, or RDF/Turtle.</span></div><div className="export-links"><button onClick={()=>exportAs('json')}>JSON</button><button onClick={()=>exportAs('ttl')}>Turtle</button></div></div></section>
   <footer><span>GraphQA Lab · Interactive knowledge graph workspace</span><button onClick={loadExample}>Restore demo knowledge base</button></footer>
  </main>
  {showForm&&<div className="modal-backdrop" onMouseDown={e=>{if(e.target===e.currentTarget)setShowForm(false);}}><div className="modal"><div className="modal-head"><div><span className="eyebrow">{editing?'UPDATE FACT':'NEW FACT'}</span><h2>{editing?'Edit triple':'Add knowledge triple'}</h2></div><button className="icon-btn" onClick={()=>setShowForm(false)}><X size={18}/></button></div><p className="muted">Define a subject, its relationship, and the object it points to.</p><label>Subject<input autoFocus value={form.s} onChange={e=>setForm({...form,s:e.target.value})} placeholder="e.g. Marie Curie"/></label><label>Predicate / relationship<input value={form.p} onChange={e=>setForm({...form,p:e.target.value})} placeholder="e.g. born_in"/></label><label>Object<input value={form.o} onChange={e=>setForm({...form,o:e.target.value})} placeholder="e.g. Warsaw"/></label><div className="modal-actions"><button className="btn ghost" onClick={()=>setShowForm(false)}>Cancel</button><button className="btn primary" onClick={save} disabled={!form.s.trim()||!form.p.trim()||!form.o.trim()}>{editing?'Save changes':'Add triple'}</button></div></div></div>}
 </div>;
}
export default App;
