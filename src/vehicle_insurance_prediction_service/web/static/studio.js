'use strict';
(()=>{
  const open=$('#art');
  if(open.hidden)return;
  const panel=$('#studio'), status=$('#progress'), print=$('#print'), generate=$('#generate'), save=$('#save');
  const scenes=[...document.querySelectorAll('[data-scene]')];
  let selected=scenes[0], busy=false;
  let available=false;
  function describe(){
    generate.disabled=!available;
    status.textContent=available ?
      'В Cloudflare отправятся пол, возрастная группа, фон и стиль купе. Сумма премии и прогноз останутся здесь.' :
      'FLUX пока недоступен.';
  }
  open.onclick=async()=>{
    panel.showModal();
    if(busy||!print.hidden)return;
    status.textContent='Проверяем подключение…';
    generate.disabled=true;
    try{
      const res=await fetch('./api/poster/providers',{cache:'no-store'});
      available=res.ok && (await res.json()).flux;
    }catch{available=false}
    describe();
  };
  $('#exitStudio').onclick=()=>panel.close();
  for(const b of scenes)b.onclick=()=>{
    selected.setAttribute('aria-pressed','false');
    selected=b;
    b.setAttribute('aria-pressed','true');
    print.hidden=save.hidden=true;
    if(available)describe();
  };
  function compose(image){
    print.getContext('2d').drawImage(image,0,0,1024,1024);
    save.href=print.toDataURL('image/png');
    print.hidden=save.hidden=false;
    animate(print,[{opacity:0,transform:'translateY(18px)'},{opacity:1,transform:'none'}],650);
  }
  generate.onclick=async()=>{
    if(!available||busy)return;
    const scene=selected.dataset.scene;
    const spec={scene,trim:finishFor(data.Annual_Premium).tone,
      era:data.Vehicle_Age==='> 2 Years'?'classic':'modern',decade:Math.floor(data.Age/10)*10,gender:data.Gender,provider:'flux'};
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
      compose(image);
      image.close();
      status.textContent='';
      open.textContent='Портрет покупателя';
    }catch(e){
      status.textContent=e.message==='429'?'Генератор занят или достигнут лимит запросов.':'Не удалось создать портрет. Прогноз по-прежнему доступен.';
      open.textContent='Портрет покупателя';
    }finally{
      clearInterval(timer);
      busy=generate.disabled=false;
      generate.textContent='Создать ещё';
      for(const b of scenes)b.disabled=false;
    }
  };
})();
