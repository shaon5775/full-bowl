// Price table trained on Kaggle (model/price_table.py) from the PetFinder.my adoption data. Values are days.
const M={base:47,margin:1.2,maxDays:100,
 age:{'cat 0-2m':-15.5,'cat 3-5m':-3.3,'cat 6-11m':8.9,'cat 1-2y':11.3,'cat 3-6y':12.6,'cat 7y+':8.4,'dog 0-2m':-8.2,'dog 3-5m':4.9,'dog 6-11m':14.2,'dog 1-2y':14.4,'dog 3-6y':12.7,'dog 7y+':17.1},
 sex:{female:.5,male:-3.8},size:{small:-1.1,medium:.8,large:-3.2,xl:-11.8},fur:{short:1.9,medium:-1.2,long:-12.6},
 ster:{yes:5.2,no:-1.4},health:{healthy:-.2,minor:5.7,serious:12.6},breed:{local:3.4,named:-9.6}};
// Real share of pets by waiting time (same day, 1-7, 8-30, 31-90, 100+ days) for five forecast groups, unseen rescuers.
const WAIT=[[35,[.052,.338,.296,.187,.127]],[42,[.023,.261,.334,.217,.165]],[49,[.031,.211,.295,.233,.231]],[57,[.02,.169,.256,.231,.324]],[999,[.016,.085,.177,.212,.51]]];
const ageGroup=(kind,m)=>kind+' '+(m<=2?'0-2m':m<=5?'3-5m':m<=11?'6-11m':m<=35?'1-2y':m<=83?'3-6y':'7y+');
// Food cost per day in RM: feeding chart grams x Malaysian shop price, rounded up. See FOOD-COST-SOURCES.md.
const foodCost=p=>p.kind==='cat'?.9:{small:1.7,medium:2.7,large:3.7,xl:4.5}[p.size];
function forecast(p){
  const parts=[['Age',M.age[ageGroup(p.kind,p.age)]],['Sex',M.sex[p.sex]],['Size',M.size[p.size]],['Fur',M.fur[p.fur]],['Sterilised',M.ster[p.ster]],['Health',M.health[p.health]],['Breed',M.breed[p.breed]]];
  const days=Math.min(100,Math.max(3,M.base+parts.reduce((a,x)=>a+x[1],0)));
  return {days,parts,food:foodCost(p),price:Math.ceil(days*M.margin*foodCost(p))};
}
function drawWait(days,rnd=Math.random){
  const s=WAIT.find(w=>days<w[0])[1]; let u=rnd()*s.reduce((a,b)=>a+b,0),k=0; while(k<4&&(u-=s[k])>0)k++;
  const r=[[0,0],[1,7],[8,30],[31,90],[100,100]][k]; return r[0]+Math.floor(rnd()*(r[1]-r[0]+1));
}
