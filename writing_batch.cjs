// Fast deterministic Monte Carlo with class-conditional held-out EEG replay.
// This evaluates an oracle copy task, not a live BCI user or independent trials.
const fs=require('fs');
const alphabet=[...'abcdefghijklmnopqrstuvwxyz .,!?'];
function randomStates(seed){return [0,1,2,3].map(c=>(((seed+1)*2654435761+(c+1)*2246822519)>>>0)||1);}
function draw(states,c,n){let x=states[c];x^=x<<13;x^=x>>>17;x^=x<<5;states[c]=x>>>0;return states[c]%n;}
function options(text,bank){return [...new Set([...(bank[text]||[]).slice(0,3),...alphabet])];}
function simulate(data,target,bank,layout,threshold,seed,cap=2000){
  let text='',items=layout==='insert'?options('',bank):alphabet,stack=[],menu=false;
  let wrong=0,rejected=0,deletions=0,n=0;const states=randomStates(seed);
  while(n<cap&&text!==target){
    const good=target.startsWith(text),remaining=good?target.slice(text.length):'';
    const candidates=(bank[text]||[]).slice(0,2);let intent=3;
    const width=Math.ceil(items.length/3);
    if(layout==='insert'){
      let choice='';if(good)for(const s of items)if(remaining.startsWith(s)&&s.length>choice.length)choice=s;
      if(choice)intent=Math.floor(items.indexOf(choice)/width);
    }else if(menu){
      if(!good)intent=2;
      else {let len=0;for(let i=0;i<candidates.length;i++)if(remaining.startsWith(candidates[i])&&candidates[i].length>len){intent=i;len=candidates[i].length;}}
    }else if(good){
      const suggestion=!stack.length&&candidates.some(s=>remaining.startsWith(s));
      if(!suggestion){const index=items.indexOf(remaining[0]);if(index>=0)intent=Math.floor(index/width);}
    }
    const q=data[intent],index=draw(states,intent,q.commands.length),command=q.commands[index];n++;
    if(q.confidence[index]<threshold){rejected++;continue;}
    if(command!==intent)wrong++;
    if(layout!=='insert'&&menu){
      if(command===2){text=text.slice(0,-1);deletions++;menu=false;}
      else if(command===3)menu=false;
      else if(command<candidates.length){text+=candidates[command];menu=false;}
      stack=[];items=alphabet;
    }else if(command===3){
      if(stack.length)items=stack.pop();
      else if(layout!=='insert'&&candidates.length)menu=true;
      else {text=text.slice(0,-1);deletions++;items=layout==='insert'?options(text,bank):alphabet;}
    }else{
      const group=items.slice(command*width,(command+1)*width);
      if(group.length===1){text+=group[0];stack=[];items=layout==='insert'?options(text,bank):alphabet;}
      else if(group.length){stack.push(items);items=group;}
    }
  }
  return {completed:text===target,attempts:n,wrong_commands:wrong,rejected,deletions};
}
function gate(raw,scores,minScore,minLength){
  const bank=Object.create(null);
  for(const [prefix,words] of Object.entries(raw)){
    const accepted=words.filter((w,i)=>(scores[prefix]||[])[i]>=minScore&&w.length>=minLength).slice(0,2);
    if(accepted.length)bank[prefix]=accepted;
  }return bank;
}
function configs(mode){
  if(mode==='keyboard'||mode==='legacy_sampler')return [0,.5].map(threshold=>({threshold,minScore:null,minLength:null}));
  const all=[];for(const threshold of [0,.5])for(const minScore of [.25,.5,.75])for(const minLength of [3,4])all.push({threshold,minScore,minLength});return all;
}
function better(a,b){return !b||a.completed>b.completed||(a.completed===b.completed&&a.meanAttempts<b.meanAttempts);}
function main(inputPath,out){
  const input=JSON.parse(fs.readFileSync(inputPath,'utf8'));
  fs.mkdirSync(out,{recursive:true});
  const tasks=input.tasks.filter(t=>t.split==='test'),dev=input.tasks.filter(t=>t.split==='dev');
  const modes=['keyboard','legacy_sampler','reranked_insert','stable_reranked'];
  const legacy=Object.assign(Object.create(null),input.legacy),empty=Object.create(null),banks=new Map();
  function bankFor(mode,config){
    if(mode==='keyboard')return empty;if(mode==='legacy_sampler')return legacy;
    const key=config.minScore+':'+config.minLength;
    if(!banks.has(key))banks.set(key,gate(input.suggestions,input.relative_scores,config.minScore,config.minLength));return banks.get(key);
  }
  const policies=[],rows=[];let pair=0;
  for(const fold of input.folds){
    for(const mode of modes){
      let selected=null;
      for(const config of configs(mode)){
        const bank=bankFor(mode,config),layout=mode==='legacy_sampler'||mode==='reranked_insert'?'insert':'stable';
        let completed=0,attempts=0,count=0;
        for(const task of dev)for(let seed=0;seed<3;seed++){
          const r=simulate(fold.validation,task.target,bank,layout,config.threshold,seed,input.cap);completed+=+r.completed;attempts+=r.attempts;count++;
        }
        const candidate={config,completed,meanAttempts:attempts/count,episodes:count};
        if(better(candidate,selected))selected=candidate;
      }
      policies.push({subject:fold.subject,budget:fold.budget,mode,...selected});
      const bank=bankFor(mode,selected.config),layout=mode==='legacy_sampler'||mode==='reranked_insert'?'insert':'stable';
      for(const sample of fold.test)for(const task of tasks)for(let seed=0;seed<input.simulationSeeds;seed++){
        const r=simulate(sample.queues,task.target,bank,layout,selected.config.threshold,seed,input.cap);
        rows.push({subject:fold.subject,budget:fold.budget,split_seed:sample.split_seed,task_id:task.id,seed,mode,...r});
      }
    }
    pair++;
    fs.writeFileSync(out+'/progress.json',JSON.stringify({folds:pair,totalFolds:input.folds.length,episodes:rows.length}));
    console.log(`Writing fold ${pair}/${input.folds.length}; episodes=${rows.length}`);
  }
  const summary=[];
  for(const mode of modes)for(const budget of [...new Set(input.folds.map(f=>f.budget))]){
    const chosen=rows.filter(r=>r.mode===mode&&r.budget===budget);
    summary.push({mode,budget,episodes:chosen.length,completed:chosen.filter(r=>r.completed).length,
      completion_rate:chosen.filter(r=>r.completed).length/chosen.length,
      mean_attempts_including_capped_failures:chosen.reduce((a,r)=>a+r.attempts,0)/chosen.length});
  }
  const subjectSummary=[];
  for(const mode of modes)for(const budget of [...new Set(input.folds.map(f=>f.budget))])for(const subject of [...new Set(input.folds.map(f=>f.subject))]){
    const chosen=rows.filter(r=>r.mode===mode&&r.budget===budget&&r.subject===subject);
    subjectSummary.push({mode,budget,subject,completion_rate:chosen.filter(r=>r.completed).length/chosen.length,
      mean_attempts:chosen.reduce((a,r)=>a+r.attempts,0)/chosen.length});
  }
  fs.writeFileSync(out+'/policies.json',JSON.stringify(policies,null,2));
  fs.writeFileSync(out+'/summary.json',JSON.stringify(summary,null,2));
  fs.writeFileSync(out+'/subject_summary.json',JSON.stringify(subjectSummary,null,2));
  fs.writeFileSync(out+'/episodes.jsonl',rows.map(r=>JSON.stringify(r)).join('\n'));
  fs.writeFileSync(out+'/completed.json',JSON.stringify({complete:true,episodes:rows.length,testTasks:tasks.length,devTasks:dev.length,folds:input.folds.length,simulationSeeds:input.simulationSeeds,cap:input.cap}));
  console.log('FULL WRITING EVALUATION COMPLETE');
}
module.exports={simulate,gate,randomStates};
if(require.main===module)main(process.argv[2],process.argv[3]);
