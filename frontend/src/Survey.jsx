import {useState,useEffect,useRef} from 'react'
import {MapPin,Wrench,Users,Wallet,ArrowRight,RotateCcw,FlaskConical} from 'lucide-react'
import options from './categories.json'
import sample from './sample.json'

const groups = [
  ['Inspection & location',MapPin,[
    ['date_recorded','Inspection date','date','Survey date, 1969–2068'],
    ['region','Region'],['lga','Local government area'],['ward','Ward'],['basin','Water basin'],
    ['longitude','Longitude','number','Decimal degrees, −180 to 180',-180,180],
    ['latitude','Latitude','number','Decimal degrees, −90 to 90',-90,90],
    ['gps_height','GPS height','number','Elevation in metres']]],
  ['Construction & water supply',Wrench,[
    ['construction_year','Construction year','int','Four-digit year or source code 0',0,9999],
    ['waterpoint_type','Waterpoint type'],['source','Water source'],['extraction_type','Extraction type'],
    ['water_quality','Water quality'],['installer','Installer','text','Person or organization']]],
  ['Management & community',Users,[
    ['scheme_name','Scheme name'],['scheme_management','Scheme management'],['management','Management'],
    ['population','Population','int','People served',0],['public_meeting','Public meeting','flag'],
    ['permit','Permit','flag']]],
  ['Funding & payment',Wallet,[
    ['funder','Funder'],['payment_type','Payment type'],['amount_tsh','Amount (TSH)','number','Recorded survey amount',0]]]
]
const fields=groups.flatMap(group=>group[2])
function validate(draft){
  const errors={}
  for(const [key,,type,,min,max] of fields){
    const value=draft[key]
    if(value===null) continue
    if(!String(value??'').trim()) errors[key]='Enter a value or mark Unknown.'
    else if(type==='date' && (value<'1969-01-01'||value>'2068-12-31')) errors[key]='Choose a valid date from 1969 to 2068.'
    else if(type==='number'||type==='int'){
      const n=Number(value)
      if(!Number.isFinite(n)||n<min||n>max) errors[key]='Enter a number in the indicated range.'
      else if(type==='int'&&!Number.isSafeInteger(n)) errors[key]='Enter a whole number.'
      else if(key==='construction_year' && n!==0 && n<1000) errors[key]='Enter a four-digit year or 0.'
    }
  }
  return errors
}
function payload(draft){
  return Object.fromEntries(fields.map(([key,,type])=>{
    let value=draft[key]
    if(value!==null){
      if(type==='date'){
        const [year,month,day]=value.split('-')
        value=month+'/'+day+'/'+year.slice(-2)
      }else if(type==='number'||type==='int') value=Number(value)
      else if(type==='flag') value=String(value)==='true'
    }
    return [key,value]
  }))
}

export default function Survey({draft,setDraft,sampleMode,setSampleMode,pending,error,setError,submit}){
  const [errors,setErrors]=useState({})
  const feedback=useRef()
  const issues=error?.fields || errors
  const count=fields.length-Object.keys(validate(draft)).length
  useEffect(()=>{if(error)feedback.current?.focus()},[error])
  function update(key,value){
    setError(null)
    setErrors(old=>({...old,[key]:undefined}))
    setDraft({...draft,[key]:value})
  }
  function replace(next){
    if(Object.keys(draft).length && !window.confirm('Replace the current survey?'))return
    setSampleMode(Boolean(next.date_recorded))
    setDraft(next);setErrors({});setError(null)
  }
  function send(e){
    e.preventDefault()
    const invalid=validate(draft)
    setErrors(invalid);setError(null)
    const first=Object.keys(invalid)[0]
    if(first) document.getElementById(first)?.focus()
    else submit(payload(draft))
  }
  return <form onSubmit={send} noValidate>
    <div className="row"><h1>Waterpoint assessment</h1>
      <button type="button" className="secondary" disabled={pending} onClick={()=>replace({...sample,date_recorded:'2013-03-14'})}><FlaskConical size={17}/>Load sample</button></div>
    <p>All 23 fields are required (*). Mark Unknown to send an explicit null. Your draft clears on refresh.</p>
    <p>Choose a suggested category or enter the surveyed name. The source category “unknown” is distinct from a missing value.</p>
    {sampleMode && <p className="notice">Based on a sample survey · Demonstration inputs only</p>}
    {groups.map(([name,Icon,items])=><section key={name} className="card">
      <h2><Icon size={21}/> {name}</h2>
      <div className="grid fields">{items.map(([key,label,type='text',hint,min,max])=>{
        const unknown=draft[key]===null
        const props={id:key,name:key,value:draft[key]??'',disabled:pending||unknown,required:!unknown,
          'aria-invalid':!!issues[key],'aria-describedby':key+'-help',onChange:e=>update(key,e.target.value)}
        return <div key={key} className="field">
          <div className="row"><label htmlFor={key}>{label} *</label>
          <label className="unknown"><input type="checkbox" checked={unknown} disabled={pending}
            aria-label={label+' unknown'} onChange={e=>update(key,e.target.checked?null:'')}/>Unknown</label></div>
          {type==='flag'?<select {...props}><option value="">Select…</option><option value="true">Yes</option><option value="false">No</option></select>:
            <input {...props} type={type==='int'?'number':type} min={type==='date'?'1969-01-01':min}
              max={type==='date'?'2068-12-31':max} step={type==='number'?'any':undefined} maxLength={512}
              list={options[key]?key+'-list':undefined} placeholder={unknown?'Unknown':options[key]?'Select or enter a value':''}/>}
          {options[key] && <datalist id={key+'-list'}>{options[key].map(item=><option key={item} value={item}/>)}</datalist>}
          <small id={key+'-help'} className={issues[key]?'invalid':''}>{issues[key]||hint}</small>
        </div>
      })}</div>
    </section>)}
    {error && <p role="alert" tabIndex={-1} ref={feedback} className="notice warn">{error.message} {Object.values(issues).join(' ')}</p>}
    <div className="row actions"><button className="secondary" type="button" disabled={pending} onClick={()=>replace({})}><RotateCcw size={16}/>Reset</button>
    <span>{count} / 23 complete</span><button className="primary" disabled={pending}>{pending?'Assessing…':'Run assessment'}<ArrowRight size={17}/></button></div>
  </form>
}
