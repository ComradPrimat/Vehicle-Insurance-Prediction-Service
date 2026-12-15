'use strict';
(()=>{
  const open=$('#art');
  if(open.hidden)return;
  const panel=$('#studio'), status=$('#progress'), print=$('#print'), generate=$('#generate'), save=$('#save');
  const scenes=[...document.querySelectorAll('[data-scene]')];
  let selected=scenes[0], busy=false;
  const provider=$('#provider');
  let available={};
  function describe(){
    const cloud=provider.value==='flux';
    const connected=available[provider.value];
    generate.disabled=!connected;
    status.textContent=connected ?
      (cloud?'В Cloudflare отправятся пол, возрастная группа, фон и стиль купе. Сумма премии и прогноз останутся здесь.':'На своём сервере · около минуты. Генератор получит пол, возрастную группу, фон и стиль купе.') :
      (cloud?'FLUX пока не подключён. Нужен доступ к Cloudflare Workers Free.':'Сервер генерации недоступен.');
  }
  provider.onchange=()=>{
    print.hidden=save.hidden=true;
    describe();
  };
  open.onclick=async()=>{
    panel.showModal();
    if(busy||!print.hidden)return;
    status.textContent='Проверяем подключение…';
    generate.disabled=true;
    provider.disabled=true;
    try{
      const res=await fetch('./api/poster/providers',{cache:'no-store'});
      available=await res.json();
    }catch{available={}}
    provider.disabled=false;
    describe();
  };
  $('#exitStudio').onclick=()=>panel.close();
  for(const b of scenes)b.onclick=()=>{
    selected.setAttribute('aria-pressed','false');
    selected=b;
    b.setAttribute('aria-pressed','true');
    print.hidden=save.hidden=true;
    if(!provider.disabled)describe();
  };
  function compose(image,score,scene){
    const pen=print.getContext('2d');
    pen.fillStyle='#101116';pen.fillRect(0,0,1024,1280);
    pen.drawImage(image,0,0,1024,1024);
    pen.fillStyle='#eef1f7';
    pen.font='600 48px Arial';
    pen.fillText('Отклик',54,1130);
    pen.font='36px Arial';
    pen.fillStyle='#a8b7cb';pen.fillText(scene,54,1200);
    pen.textAlign='right';
    pen.fillText('Вероятность отклика',970,1200);
    pen.font='600 84px Arial';pen.fillStyle='#fff';
    pen.fillText(fmt(score*100)+'%',970,1136);
    pen.textAlign='left';
    save.href=print.toDataURL('image/png');
    print.hidden=save.hidden=false;
    animate(print,[{opacity:0,transform:'translateY(18px)'},{opacity:1,transform:'none'}],650);
  }
  generate.onclick=async()=>{
    if(!available[provider.value]||busy)return;
    const score=target,scene=selected.dataset.scene;
    const spec={scene,trim:finishFor(data.Annual_Premium).tone,
      era:data.Vehicle_Age==='> 2 Years'?'classic':'modern',decade:Math.floor(data.Age/10)*10,gender:data.Gender,provider:provider.value};
    provider.disabled=true;
    busy=generate.disabled=true;
    print.hidden=save.hidden=true;
    for(const b of scenes)b.disabled=true;
    const start=Date.now();
    const progress=()=>{
      const time=Math.floor((Date.now()-start)/1000);
      open.textContent='Портрет · '+time+' с';
      status.textContent='Создаём портрет · '+time+' с. Можно закрыть окно и продолжить работу.';
    };
    progress();
    const timer=setInterval(progress,1000);
    try{
      const r=await fetch('./api/poster',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify(spec),signal:AbortSignal.timeout(170000)});
      if(!r.ok)throw Error(String(r.status));
      const image=await createImageBitmap(await r.blob());
      compose(image,score,selected.textContent);
      image.close();
      status.textContent='Прогноз на момент создания. Портрет вымышленный.';
      open.textContent='Портрет готов';
    }catch(e){
      status.textContent=e.message==='429'?'Генератор занят или достигнут лимит запросов.':'Не удалось создать портрет. Прогноз по-прежнему доступен.';
      open.textContent='Мой портрет';
    }finally{
      clearInterval(timer);
      busy=generate.disabled=provider.disabled=false;
      generate.textContent='Создать ещё';
      for(const b of scenes)b.disabled=false;
    }
  };
})();
