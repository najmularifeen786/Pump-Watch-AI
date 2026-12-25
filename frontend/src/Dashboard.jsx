import {ArrowRight,CheckCircle2,Wrench,CircleX,MapPin,Cpu,Info,Layers,SlidersHorizontal,ChartNoAxesColumn} from 'lucide-react'

const classes = [
  [CheckCircle2,'Functional','The waterpoint is operating and supplying water at inspection.'],
  [Wrench,'Functional needs repair','The waterpoint is working but requires maintenance or repair.'],
  [CircleX,'Non functional','The waterpoint is not supplying water at the time of inspection.']
]
export function Statuses(){
  return <section><h2>Waterpoint status classes</h2><div className="grid classes">
    {classes.map(([Icon,title,text],i)=><article key={title} className={'card tone'+i}>
      <span className="badge"><Icon/></span><div><h3>{title}</h3><p>{text}</p></div>
    </article>)}</div></section>
}
function Model({model,status,refresh}){
  if(!model) return <div className="card">{status==='Checking'?'Checking model…':'Model information unavailable.'} <button onClick={refresh}>Refresh</button></div>
  return <div className="card metadata">{[
    [Cpu,'Algorithm',model.algorithm],[Layers,'Classification',model.classes.length+' classes'],
    [ChartNoAxesColumn,'Transformed features',model.transformed_features],
    [SlidersHorizontal,'Repair threshold',model.repair_threshold.toFixed(2)]
  ].map(([Icon,label,value])=><div key={label}><Icon/><div><small>{label}</small><strong>{value}</strong></div></div>)}</div>
}
export function Dashboard(props){
  return <>
    <section className="hero">
      <div className="intro">
        <div className="eyebrow"><MapPin size={16}/> Tanzania · Water infrastructure</div>
        <h1>Waterpoint status<br/>assessment</h1>
        <p>Use survey data to classify a waterpoint, review prediction reliability and explore the factors behind each result.</p>
        <a className="primary" href="#assessment">New assessment <ArrowRight size={18}/></a>
      </div>
    </section>
    <section><div className="row"><h2>Model overview</h2><a className="link" href="#model">View model guide <ArrowRight size={16}/></a></div><Model {...props}/></section>
    <Statuses/>
    <div className="notice"><Info size={19}/>This model classifies waterpoint status at inspection time. It does not forecast future breakdown dates.</div>
  </>
}
export function Guide(props){
  const m=props.model
  return <><h1>Model guide</h1><p>Inspect the classifier configuration and learn how to read each result.</p>
    <section><Model {...props}/></section>
    {m && <section className="card prose"><h2>{m.task}</h2>
    <p>{m.algorithm} uses {m.estimators} estimators and {m.representation} inputs for {m.classification}. Temperature is {m.temperature.toFixed(1)}. The model was frozen on {m.frozen_utc.slice(0,10)}.</p>
    <p>Repair requires a score of at least {m.repair_threshold.toFixed(2)}. Otherwise the stronger alternative wins, even when repair leads. Scores do not guarantee outcomes.</p></section>}
    <Statuses/>
    <section className="card prose"><h2>Interpreting a decision</h2>
      <p><b>Reliability.</b> Entropy measures how spread out the scores are. A small margin means the leading classes are close. Input warnings compare the survey with training data. Human review remains a suggestion.</p>
      <p><b>SHAP.</b> Contributions explain changes to one class’s raw model score. An encoded category can contribute through its absence. These effects do not establish cause.</p>
      <p>The model describes inspection-time status and cannot predict future breakdown dates. Your draft and latest result stay in this tab’s memory until refresh.</p>
      <a className="primary" href="#assessment">Open assessment <ArrowRight size={17}/></a>
    </section></>
}
