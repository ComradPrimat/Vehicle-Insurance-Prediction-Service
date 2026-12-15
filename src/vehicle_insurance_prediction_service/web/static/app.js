'use strict';
const $ = s => document.querySelector(s);
const form = $('#profile'), car = $('#auto'), canvas = $('#track canvas'), ctx = canvas.getContext('2d');
const sections = ['Водитель','Автомобиль','Полис'];
const fields = [
  [['Age','Возраст',44], ['Gender','Пол','Male',['Male','Мужской'],['Female','Женский']],
   ['Driving_License','Права',1,[0,'Нет'],[1,'Есть']], ['Region_Code','Регион',28],
   ],
  [['Previously_Insured','Есть страховка',0,[0,'Нет'],[1,'Да']], ['Vehicle_Age','Возраст машины','1-2 Year',['< 1 Year','До года'],['1-2 Year','1–2 года'],['> 2 Years','Более 2 лет']],
   ['Vehicle_Damage','Повреждения','Yes',['No','Нет'],['Yes','Да']]],
  [['Annual_Premium','Премия за год',40454],['Policy_Sales_Channel','Канал продаж',26],
   ['Vintage','Дней с компанией',217]]
];
const initial = Object.fromEntries(fields.flat().map(([key,,v]) => [key,v]));
let data = {...initial}, motion = !matchMedia('(prefers-reduced-motion: reduce)').matches;
let current = 0, target = 0, previous = null, sequence = 0, timer, controller, tween;
const fmt = n => n.toFixed(2).replace('.',',');
function animate(el, frames, duration=400) {
  if(motion) el.animate(frames,{duration,easing:'cubic-bezier(.2,.7,.2,1)'});
}
let controls;
const number = v => v.toLocaleString('ru-RU');
function groupSummary(){
  const el=$('#observed');
  if(!el)return;
  const [n,yes]=controls.groups[[data.Vehicle_Age,data.Vehicle_Damage,data.Previously_Insured].join('|')] || [0,0];
  el.innerHTML='<strong>Отклик в похожей группе</strong><br>'+
    (n ? number(yes)+' из '+number(n)+' · '+fmt(100*yes/n)+'%' : 'Нет примеров')+
    '<p>В контрольной выборке совпадают возраст авто, история повреждений и наличие страховки.</p>'+
    (n<100?'<em>Мало наблюдений. Прогноз может быть неточным.</em>':'');
}
function numericControl(row,key,title,set){
  const [min,max]=controls[key];
  const premium=key==='Annual_Premium';
  const label=document.createElement('label');
  label.textContent=title;
  const input=document.createElement('input');
  Object.assign(input,{name:key,type:'number',required:true,min,max,step:premium?'any':'1',value:data[key]});
  label.append(input);
  const range=document.createElement('input');
  Object.assign(range,{type:'range',min:premium?0:min,max:premium?1000:max});
  range.setAttribute('aria-label',title+' — шкала');
  const ends=document.createElement('div');
  ends.className='ends';
  ends.innerHTML='<span>'+number(min)+'</span><span>'+number(max)+'</span>';
  const hint=document.createElement('small');
  hint.id=key+'-hint';
  hint.setAttribute('aria-live','polite');
  input.setAttribute('aria-describedby',hint.id);
  row.append(label,range,ends,hint);
  function sync(){
    const v=input.valueAsNumber;
    const valid=input.validity.valid;
    row.classList.toggle('invalid',!valid);
    input.setAttribute('aria-invalid',!valid);
    hint.textContent=!valid?'Допустимо от '+number(min)+' до '+number(max):
      premium && v>controls.lastSplit?'После '+number(controls.lastSplit)+' меняется только отделка.':'';
    if(!valid)return;
    range.value=premium?Math.round(1000*Math.log(v/min)/Math.log(max/min)):v;
    range.setAttribute('aria-valuetext',number(v));
    range.style.setProperty('--pos',(range.value-range.min)/(range.max-range.min)*100+'%');
  }
  input.onfocus=()=>input.select();
  input.oninput=()=>{
    sync();
    if(input.validity.valid)set(input.valueAsNumber);
    else predict();
  };
  range.oninput=()=>{
    input.value=premium?Math.round(min*Math.pow(max/min,range.valueAsNumber/1000)):range.value;
    sync();
    set(input.valueAsNumber);
  };
  sync();
}
let selectedTab=0;
const profiles=[...document.querySelectorAll('.driver')];
let activeProfile=0, previousProfile=-1;
function driver(){
  const ageIndex=Math.min(5,Math.floor((data.Age-20)/10));
  const index=ageIndex+(data.Gender==='Female'?6:0);
  if(index===previousProfile){$('#auto img').alt=$('#auto img').alt.split('Отделка')[0]+'Отделка — '+finishFor(data.Annual_Premium).name;return;}
  const next=profiles[1-activeProfile];
  next.style.backgroundPosition=(index%3*50)+'% '+(Math.floor(index/3)*100/3)+'%';
  next.classList.add('visible');
  profiles[activeProfile].classList.remove('visible');
  activeProfile=1-activeProfile;
  previousProfile=index;
  $('#cabin').dataset.profile=index;
  const label=data.Gender==='Female'?'женщиной':'мужчиной';
  $('#auto img').alt='Купе с '+label+' за рулём, возраст '+(ageIndex*10+20)+'–'+(ageIndex===5?85:ageIndex*10+29)+' лет. Отделка — '+finishFor(data.Annual_Premium).name;
}
// Visual tiers are deliberately independent of the classifier.
const finishes=[
  {name:'Графит',tone:'graphite',min:0},
  {name:'Сатин',tone:'silver',min:24000},
  {name:'Кобальт',tone:'blue',min:47000},
  {name:'Обсидиан',tone:'onyx',min:85000},
  {name:'Шампань',tone:'champagne',min:180000}
];
function finishFor(premium){
  return finishes.filter(f=>premium>=f.min).at(-1);
}
function touch(key){
  const trim=finishFor(data.Annual_Premium);
  car.dataset.trim=trim.tone;
  car.style.setProperty('--lustre',Math.log(data.Annual_Premium/2630)/Math.log(540165/2630));

  driver();
  const driving=data.Driving_License===1;
  car.classList.toggle('licensed',driving);
  car.classList.toggle('parked',!driving);
  car.dataset.age={'< 1 Year':'new','1-2 Year':'modern','> 2 Years':'classic'}[data.Vehicle_Age];
  $('#finishName').textContent=trim.name;
  if(['Annual_Premium','Vehicle_Age','Vehicle_Damage','Previously_Insured'].includes(key)){
    const finish=$('#finish');
    if(!finish.getAnimations().length)animate(finish,[
      {backgroundPosition:'100% 0',opacity:0},{opacity:.75,offset:.42},
      {backgroundPosition:'0% 0',opacity:0}],980);
  }
  if(key==='Vehicle_Damage'){
    animate($('#scratch'),[{strokeDasharray:'0 90'},{strokeDasharray:'90 0'}],750);
  }
  if(key==='Previously_Insured'&&data.Previously_Insured){
    animate($('#protection'),[{strokeDasharray:'0 1400'},{strokeDasharray:'1400 0'}],1000);
  }
  groupSummary();
  if(motion) impulse=1;


  car.classList.toggle('insured',data.Previously_Insured===1);
  car.classList.toggle('damaged',data.Vehicle_Damage==='Yes');
  if(key==='Region_Code'||key==='Policy_Sales_Channel'){
    $('#light').getAnimations().forEach(a=>a.cancel());
    animate($('#light'),[{opacity:0},{opacity:.85,offset:.27},{opacity:0}],540);
  }
}
function switchTab(index,focus=false){
  const active=$('#fields fieldset:not([hidden])');
  const invalid=active?.querySelector(':invalid');
  if(invalid && active.id!==('panel-'+index)){
    invalid.reportValidity();
    return;
  }
  selectedTab=index;
  const buttons=$('#tabs').children;
  for(let i=0;i<buttons.length;i++){
    const show=i===index;
    buttons[i].setAttribute('aria-selected',show);
    buttons[i].tabIndex=show?0:-1;
    $('#panel-'+i).hidden=!show;
  }
  $('#tabs').style.setProperty('--index',index);
  if(focus)buttons[index].focus();
  animate($('#panel-'+index),[{opacity:0,transform:'translateY(5px)'},{opacity:1,transform:'none'}],260);
}
function render(){
  $('#tabs').replaceChildren();
  $('#fields').replaceChildren();
  fields.forEach((group,n)=>{
    const container=document.createElement('fieldset');
    container.id='panel-'+n;
    container.hidden=true;
    container.setAttribute('role','tabpanel');
    container.setAttribute('aria-labelledby','tab-'+n);
    const tab=document.createElement('button');
    tab.id='tab-'+n;
    tab.type='button';
    tab.textContent=sections[n];
    tab.setAttribute('role','tab');
    tab.setAttribute('aria-controls',container.id);
    tab.onclick=()=>switchTab(n);
    tab.onkeydown=e=>{
      const next={ArrowLeft:(n+2)%3,ArrowRight:(n+1)%3,Home:0,End:2}[e.key];
      if(next!==undefined){e.preventDefault();switchTab(next,true)}
    };
    $('#tabs').append(tab);
    $('#fields').append(container);
    for(const [key,title,,...opts] of group){
      const row=document.createElement('div');
      row.className='field';
      row.dataset.key=key;
      container.append(row);
      function set(v){
        data[key]=v;
        touch(key);
        predict();
      }
      if(key==='Region_Code'||key==='Policy_Sales_Channel'){
        row.innerHTML='<label>'+title+'<select name="'+key+'"></select></label>';
        const select=row.querySelector('select');
        for(const v of controls[key])select.add(new Option(String(v),v,false,v===data[key]));
        select.onchange=()=>set(Number(select.value));
      }else if(!opts.length){
        numericControl(row,key,title,set);
        if(key==='Annual_Premium'){
          const trim=document.createElement('span');
          trim.id='finishName';
          row.append(trim);
        }
      }else if(opts.length===2 && key!=='Gender'){
        const b=document.createElement('button');
        b.type='button'; b.name=key;
        b.setAttribute('role','switch');
        b.setAttribute('aria-label',title);
        b.innerHTML='<span>'+title+'</span><i></i>';
        const on=opts[1][0];
        b.setAttribute('aria-checked',data[key]===on);
        b.onclick=()=>{
          const checked=data[key]!==on;
          b.setAttribute('aria-checked',checked);
          set(checked?on:opts[0][0]);
        };
        row.append(b);
      }else{
        row.innerHTML='<label>'+title+'<select name="'+key+'"></select></label>';
        const select=row.querySelector('select');
        opts.forEach(([v,t])=>select.add(new Option(t,v,false,v===data[key])));
        select.onchange=()=>{set(select.value);animate(car,[{filter:'brightness(1.45)'},{filter:'none'}],850)};
      }
    }
  });
  switchTab(selectedTab);
  touch();
}
function show(v){
  current=v;
  $('#value').textContent=fmt(v*100)+'%';

}
function predict(){
  const id=++sequence;
  clearTimeout(timer);
  controller?.abort();
  cancelAnimationFrame(tween);
  $('#why').disabled=true;
  $('#art').disabled=true;

  $('#change').textContent='Обновляем…';
  if(!form.checkValidity()){
    $('#change').textContent='Проверь значения полей';
    $('#value').textContent='—';
    return;
  }
  timer=setTimeout(async()=>{
    controller=new AbortController();
    try{
      const result=await request('predict',controller.signal);
      if(id!==sequence)return;
      target=result.probability;
      const diff=(target-previous)*100;
      $('#change').textContent=previous===null?'':(diff>0?'+':'')+fmt(diff)+' п. п.';
      previous=target;
      $('#why').disabled=false;
      $('#art').disabled=false;

      const from=current,start=performance.now();
      function update(t){
        const k=motion?Math.min(1,Math.max(0,(t-start)/650)):1;
        show(from+(target-from)*(1-(1-k)**4));
        if(k<1)tween=requestAnimationFrame(update);
      }
      tween=requestAnimationFrame(update);
    }catch(e){
      if(id===sequence){
        $('#change').innerHTML='<button>Нет прогноза · Повторить ↻</button>';
        $('#change button').onclick=predict;
        $('#value').textContent='—';
      }
    }
  },previous===null?0:140);
}
async function request(action,signal,profile=data){
  const res=await fetch('./api/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(profile),signal});
  if(!res.ok)throw Error(res.status);
  return res.json();
}
async function explain(){
  const el=$('#factors');
  const snapshot={...data},id=sequence;
  $('#reasons').showModal();
  el.textContent='Считаем вклад каждого признака…';
  try{
    const r=await request('explain',undefined,snapshot);
    if(sequence!==id)return;
    el.innerHTML='<p>Вероятность отклика — '+fmt(r.probability*100)+'%. Три главных фактора для этого профиля</p>';
    const max=Math.max(.00001,...r.factors.map(f=>Math.abs(f.effect)));
    for(const f of r.factors){
      const box=document.createElement('div');
      const b=document.createElement('b');
      b.textContent=f.effect>0?'↑ Выше':'↓ Ниже';
      const bar=document.createElement('i');
      bar.style.width=100*Math.abs(f.effect)/max+'%';
      if(f.effect<0){bar.style.background='#74cbbf';b.style.color='#74cbbf'}
      box.append(b,document.createTextNode(f.label),bar); el.append(box);
    }
    el.insertAdjacentHTML('beforeend','<p>Полосы показывают относительный вклад в оценку модели по SHAP. Стрелки — направление относительно базовой оценки. Это связи в данных, а не причины решения клиента.</p>');
    const compare=document.createElement('button');
    compare.id='compare';
    const alt=snapshot.Previously_Insured?'без страховки':'со страховкой';
    compare.textContent='А если наоборот? Расчёт '+alt+' →';
    compare.onclick=async()=>{
      compare.disabled=true;
      try{
        const other=await request('predict',undefined,{...snapshot,Previously_Insured:1-snapshot.Previously_Insured});
        const diff=(other.probability-r.probability)*100;
        const result=document.createElement('section');
        result.className='comparison';
        result.textContent='Тот же профиль '+alt;
        const score=document.createElement('strong');
        score.textContent=fmt(r.probability*100)+'% → '+fmt(other.probability*100)+'%';
        result.append(score, (diff>0?'+':'')+fmt(diff)+' п. п.');
        compare.replaceWith(result);
        animate(result,[{opacity:0,transform:'translateY(12px)'},{opacity:1,transform:'none'}],520);
        result.scrollIntoView({block:'nearest'});
      }catch{compare.disabled=false;compare.textContent='Повторить сравнение ↻'}
    };
    el.append(compare);
  }catch{el.textContent='Не удалось получить разбор. Попробуй ещё раз.'}
}
$('#why').onclick=explain;
$('#dismiss').onclick=()=>$('#reasons').close();
$('#about').onclick=()=>{
  $('#info').showModal();
  if(!$('#quality').textContent)loadQuality();
};
$('#close').onclick=()=>$('#info').close();
$('#guide').onclick=()=>$('#help').showModal();
$('#help .exit').onclick=()=>$('#help').close();
form.onsubmit=e=>e.preventDefault();
form.onreset=e=>{e.preventDefault();data={...initial};previous=null;selectedTab=0;render();predict()};
function loadQuality(){
  fetch('./api/model').then(r=>r.json()).then(m=>{
  if(m.holdout)$('#quality').textContent='CatBoost '+m.model_version+' · ROC AUC '+m.holdout.roc_auc.toFixed(4)+' · проверка на '+m.holdout_rows.toLocaleString('ru')+' строках.';
}).catch(()=>{});
}

// Glints stay on the lake, independent of the vehicle and dashboard.
const wheels=document.querySelectorAll('.rim');
let width,height,phase=0,last=0,frame;
let offset=0,velocity=0,impulse=0;
function roll(dt){
  const t=dt/1000;
  const goal=data.Driving_License ? -.017*impulse : .014;
  velocity+=(110*(goal-offset)-18*velocity)*t;
  offset+=velocity*t;
  impulse*=Math.exp(-t*3);
  car.style.transform='translateX('+offset*100+'%)';
  // Wheel rotation follows the actual distance travelled on the tarmac.
  for(const wheel of wheels)wheel.style.transform='rotate('+(offset/.08)+'rad)';
}
function resize(){
  width=canvas.clientWidth;
  height=canvas.clientHeight;
  const ratio=Math.min(devicePixelRatio,2);
  canvas.width=width*ratio;canvas.height=height*ratio;
  ctx.setTransform(ratio,0,0,ratio,0,0);
  draw();
}
function draw(){
  ctx.clearRect(0,0,width,height);
  for(let i=1;i<120;i++){
    const depth=(i*.618034)%1;
    const x=width*((i*.3571)%1)+Math.sin(phase*.5+i)*7;
    const opacity=.14*Math.pow((1+Math.sin(phase*1.2+i*5.4))/2,3);
    ctx.fillStyle='rgba(204,224,250,'+opacity+')';
    ctx.fillRect(x,depth*height,3+depth*14,.4+depth*.45);
  }
}
function tick(now){
  const dt=Math.min(50,now-last);
  if(dt>24){
    roll(dt);last=now;
    phase+=dt*.001;
    draw();
  }
  if(motion)frame=requestAnimationFrame(tick);
}
function setMotion(){
  cancelAnimationFrame(frame);
  $('#motion').textContent=motion?'Остановить анимацию':'Включить анимацию';
  $('#motion').setAttribute('aria-pressed',motion);
  document.body.classList.toggle('still',!motion);
  if(motion)frame=requestAnimationFrame(tick);
  else{
    car.getAnimations({subtree:true}).forEach(a=>a.cancel());
    draw();
  }
}
$('#motion').onclick=()=>{motion=!motion;setMotion()};
new ResizeObserver(resize).observe(canvas);
async function start(){
  const res=await fetch('./static/controls.json');
  if(!res.ok)throw Error('controls');
  controls=await res.json();
  render();resize();setMotion();predict();
}
start().catch(e=>{console.error(e); $('#fields').textContent='Не удалось загрузить параметры. Обновите страницу.'});
