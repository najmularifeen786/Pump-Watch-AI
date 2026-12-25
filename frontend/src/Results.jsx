import {useEffect,useState} from 'react'
import {ArrowLeft,Activity,ChartBar,ScanSearch,ShieldCheck,TriangleAlert} from 'lucide-react'
import {request} from './api'

const pct=n=>(n*100).toFixed(2)+'%'
const label=s=>s.replaceAll('_',' ')
const format=n=>n===0?'0':Math.abs(n)<0.0001?n.toExponential(2):n.toFixed(5)
function Metrics({items}){
  return <dl>{items.map(([name,value])=><div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>
}
function Decision({data:d}){
  return <section className="card decision">
    <div><small>Final predicted status</small><h2 className="capitalize">{d.prediction}</h2>
      <strong>{pct(d.decision_probability)} decision probability</strong>
      <p>Highest probability (argmax) · {d.argmax_label}</p>
      <p>Repair gate {d.repair_threshold.toFixed(2)} · {d.repair_pass?'Passed':'Below threshold'}</p>
      <b>{d.override?'Threshold changed the leading class':'No threshold override'}</b>
      <p>{d.decision_explanation}</p></div>
    <div><h3><ChartBar size={20}/>Class probabilities</h3>
      {Object.entries(d.probabilities).map(([key,value],i)=><div className={'bar tone'+i} key={key}>
        <div className="row"><span className="capitalize">{key}</span><b>{pct(value)}</b></div>
        <div className="track"><i style={{width:value*100+'%'}}/></div>
      </div>)}<p>These scores are model estimates. They do not guarantee outcomes.</p></div>
  </section>
}
function Reliability({data:d}){
  return <>
    <div className={'notice '+(d.review?'warn':'')}>{d.review?<TriangleAlert/>:<ShieldCheck/>}
      {d.review?'Human review recommended':'No review flag'} · Review is advisory. Low confidence does not prove an error or automatically reject the decision.</div>
    <Metrics items={[[ 'Maximum probability',pct(d.confidence)],['Entropy',d.entropy.toFixed(4)+' nats'],
      ['Top-two margin',pct(d.margin)],['Decision probability',pct(d.decision_probability)]]}/>
    <p>Higher entropy means more spread across classes. A smaller margin means the top two are closer.</p>
    <p><b>Confidence abstention · {d.abstain?'Yes':'No'}</b> · The {d.confidence_cutoff.toFixed(2)} cutoff is illustrative. No operational cutoff is approved.</p>
    <h3>Out-of-distribution (OOD) · {d.ood_flag?'Flagged':'No flag'} · {d.ood_score} {d.ood_score===1?'trigger':'triggers'}</h3>
    <p>Unusual inputs differ from the training reference. An OOD flag does not mean the pump has failed.</p>
    {d.ood_flag&&<><b>Affected fields · {d.ood_features.map(label).join(', ')}</b><ul>{d.ood_reasons.map(reason=><li key={reason}>{reason}</li>)}</ul></>}
    <p><b>Missing predictors</b> · {d.missing_fields.map(label).join(', ')||'None'}</p>
    <div className="tags">{Object.entries(d.input_indicators).map(([key,value])=><span key={key}>{label(key)} · {value?'Yes':'No'}</span>)}</div>
  </>
}
function Shap({data:d}){
  const max=Math.max(...d.contributions.map(c=>Math.abs(c.value)),Number.EPSILON)
  return <>
    <h3 className="capitalize">{d.prediction}</h3>
    <p>Positive values raise this class’s raw margin. Negative values lower it. SHAP values are not probabilities or percentages and do not establish causation.</p>
    <p>Each row is a transformed feature. A category can contribute through its absence. Bars show the largest changes in each direction.</p>
    {d.contributions.map(c=><div key={c.feature} className="shap">
      <span>{c.feature}</span><div className="axis"><i className={c.direction} style={{width:50*Math.abs(c.value)/max+'%'}}/></div>
      <b>{c.value>0?'+':''}{format(c.value)}</b></div>)}
    <p>{d.interpretation}</p>
    <Metrics items={[['Training background',d.background_size],['Empirical base',format(d.empirical_base)],['All contributions',format(d.contribution_sum)],['Raw margin',format(d.raw_margin)]]}/>
    <p>{d.limitation} Library base {format(d.library_base)}. Maximum reconstruction error {format(d.max_reconstruction_error)}.</p>
  </>
}
function Analysis({path,result}){
  const shap=path==='explain'
  const [data,setData]=useState(null)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function load(){
    setBusy(true);setError('')
    try{
      const response=await request(path,result.body)
      if(response.prediction!==result.prediction.prediction) throw new Error('Decision mismatch. Run a fresh assessment.')
      setData(response)
    }catch(e){setError(e.message)}
    finally{setBusy(false)}
  }
  useEffect(()=>{if(!shap)load()},[])
  return <section className="card prose"><h2>{shap?<ScanSearch/>:<Activity/>}{shap?'SHAP explanation':'Prediction reliability'}</h2>
    {data?(shap?<Shap data={data}/>:<Reliability data={data}/>):busy?<p role="status">{shap?'Computing contributions…':'Checking reliability…'}</p>:<>
      {error?<p className="notice warn" role="alert">{error}</p>:<p>Explore which transformed inputs raised or lowered the predicted class margin.</p>}
      <button className="primary" onClick={load}>{error?'Retry '+path:'Explain prediction'}</button></>}
  </section>
}
export default function Results({result}){
  return <><div className="row"><h1>Assessment results</h1><a className="link" href="#assessment"><ArrowLeft size={16}/>Back to survey</a></div>
    {result?.sampleMode && <p className="notice">Sample survey · Live model output</p>}
    {!result?<section className="card"><h2>No assessment in this session</h2><p>Results clear on refresh. Submit a survey to see a prediction.</p><a className="primary" href="#assessment">Start assessment</a></section>:
    <><Decision data={result.prediction}/><Analysis path="reliability" result={result}/><Analysis path="explain" result={result}/></>}
  </>
}
