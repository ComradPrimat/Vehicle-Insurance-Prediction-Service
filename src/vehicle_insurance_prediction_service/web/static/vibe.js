'use strict';
(()=>{
  const panel=$('#vibePanel'), score=$('#vibeScore'), status=$('#vibeStatus');
  const retry=$('#vibeRetry'), orb=$('#vibeOrb canvas'), pen=orb.getContext('2d');
  let pending, frameId;
  function stop(){
    pending?.abort();
    cancelAnimationFrame(frameId);
  }
  // Crossing contour lines share a slowly rotating phase, then settle on the answer.
  function draw(t,settle){
    const size=Math.round(orb.clientWidth*Math.min(devicePixelRatio,2));
    if(orb.width!==size)orb.width=orb.height=size;
    pen.setTransform(size/400,0,0,size/400,size/2,size/2);
    pen.clearRect(-200,-200,400,400);
    const tau=2*Math.PI;
    const wave=1-.8*settle;
    pen.globalCompositeOperation='lighter';
    for(let i=0;i<36;i++){
      const p=i/35, phase=p*tau, a=t*.64+phase*.52;
      pen.beginPath();
      for(let j=0;j<=180;j++){
        const q=j/180*tau;
        const r=125+12*Math.cos(phase+q*2+t*.45)+wave*(
          18*Math.sin(3*q+a)+11*Math.sin(5*q-t+phase)+7*Math.cos(2*q+phase-t*.4));
        pen.lineTo(r*Math.cos(q),r*Math.sin(q));
      }
      pen.closePath();
      pen.lineWidth=i%9===0?1.25:.72;
      pen.strokeStyle='hsla('+(173+99*p+14*Math.cos(t))+',90%,67%,'+(i%9===0?.6:.19)+')';
      pen.stroke();
    }
    for(let i=0;i<85;i++){
      const q=i*2.4+t*(.11+(i%6)*.055);
      const r=143+28*Math.sin(7*i+t*.5)+9*Math.cos(q*3);
      pen.fillStyle='rgba(175,222,255,'+(.35+.32*Math.sin(i+t*2))+')';
      pen.beginPath();pen.arc(Math.cos(q)*r,Math.sin(q)*r,i%8===0?1.45:.72,0,tau);pen.fill();
    }
    pen.globalCompositeOperation='source-over';
  }
  async function run(){
    stop();
    const control=pending=new AbortController(), snapshot={...data}, id=sequence;
    const base=target, start=performance.now();
    let answer=null, readyAt=Infinity;
    retry.hidden=true;
    status.textContent='LLM оценивает анкету…';
    $('#vibeBase').textContent=modelName+' · '+fmt(base*100)+'%';
    score.setAttribute('aria-hidden','true');score.textContent='···';
    function tick(now){
      const elapsed=(now-start)/1000;
      const k=motion?Math.max(0,Math.min(1,(now-readyAt)/850)):Number(answer!==null);
      const eased=1-(1-k)**4;
      draw(elapsed*1.65,eased);
      if(answer!==null && now>=readyAt){
        score.textContent=fmt(answer*100*eased)+'%';
        if(k===1){
          status.textContent='Интуиция LLM';score.setAttribute('aria-hidden','false');
          const delta=Number(fmt((answer-base)*100).replace(',','.'));
          $('#vibeBase').textContent+='  ·  '+(delta>0?'+':'')+fmt(delta)+' п. п.';
          return;
        }
      }else if(motion){
        score.textContent='·'.repeat(1+Math.floor(elapsed*3)%3);
      }
      if(motion)frameId=requestAnimationFrame(tick);
    }
    tick(start);
    const timer=setTimeout(()=>control.abort(),12000);
    try{
      const result=await request('vibe',control.signal,snapshot);
      if(pending!==control||!panel.open||sequence!==id)return;
      if(!Number.isFinite(result.probability)||result.probability<0||result.probability>1)throw Error('502');
      answer=result.probability;
      readyAt=motion?Math.max(start+950,performance.now()):0;
      if(!motion)tick(performance.now());
    }catch(error){
      if(pending!==control||!panel.open)return;
      cancelAnimationFrame(frameId);
      score.textContent='—';
      status.textContent=({'503':'LLM пока не подключена','429':'LLM занята. Попробуй позже','502':'LLM не вернула корректное число'})[error.message]||'Нет ответа от LLM';
      retry.hidden=false;
    }finally{clearTimeout(timer)}
  }
  $('#vibe').onclick=()=>{panel.showModal();run()};
  $('#vibeClose').onclick=()=>panel.close();
  panel.onclose=()=>{stop();pending=null};
  retry.onclick=run;
})();
