import {useState,useEffect,useRef} from 'react'
import {LayoutDashboard, ClipboardPlus, ChartNoAxesColumn, BookOpen, RefreshCw, Waves} from 'lucide-react'
import {request} from './api'
import {Dashboard,Guide} from './Dashboard'
import Survey from './Survey'
import Results from './Results'

const links = [['dashboard','Dashboard',LayoutDashboard],['assessment','Assessment',ClipboardPlus],
  ['results','Results',ChartNoAxesColumn],['model','Model guide',BookOpen]]
const current = () => location.hash.slice(1) || 'dashboard'

export default function App(){
  const [page,setPage] = useState(current)
  const [draft,setDraft] = useState({})
  const [sampleMode,setSampleMode] = useState(false)
  const [result,setResult] = useState(null)
  const [status,setStatus] = useState('Checking')
  const [model,setModel] = useState(null)
  const [pending,setPending] = useState(false)
  const [error,setError] = useState(null)
  const main = useRef(null)
  const checking = useRef(false)
  async function refresh(){
    if(checking.current) return
    checking.current = true
    try {
      await request('health')
      setStatus('Online')
      setModel(await request('model-info').catch(()=>null))
    } catch {setStatus('Offline');setModel(null)}
    finally {checking.current=false}
  }
  useEffect(()=>{
    refresh()
    const timer = setInterval(refresh,30000)
    const change = ()=>{setPage(current());main.current.focus();window.scrollTo(0,0)}
    window.addEventListener('hashchange',change)
    return ()=>{clearInterval(timer);window.removeEventListener('hashchange',change)}
  },[])
  async function submit(body){
    if(pending) return
    setPending(true);setError(null)
    try{
      const prediction = await request('predict',body)
      // A retry can succeed before the next scheduled health check.
      if(status==='Offline') refresh()
      setResult(old=>({prediction,body,sampleMode,revision:(old?.revision||0)+1}))
      if(current()==='assessment') location.hash='results'
    }catch(e){setError(e);refresh()}
    finally{setPending(false)}
  }
  const nav = {model,status,refresh}
  return <>
    <a className="skip" href="#main" onClick={e=>{e.preventDefault();main.current.focus()}}>Skip to content</a>
    <header><div className="wrap toolbar">
      <a className="brand" href="#dashboard"><span className="logo"><Waves size={22}/></span>Pump Watch <b>AI</b></a>
      <nav aria-label="Main">{links.map(([id,label,Icon])=>
        <a key={id} href={'#'+id} aria-current={page===id?'page':undefined}><Icon size={17}/>{label}</a>)}</nav>
      <button className={'health '+status} title="Check API connection" onClick={()=>{
        if(checking.current) return
        setStatus('Checking')
        refresh()
      }}>
        <i/>API {status.toLowerCase()}<RefreshCw size={14}/></button>
    </div></header>
    <main id="main" className="wrap" tabIndex={-1} ref={main}>
      {status==='Offline' && <div className="notice warn" role="alert">FastAPI is offline. Start the backend, then check the connection again. <button onClick={refresh}>Retry connection</button></div>}
      {page==='dashboard'?<Dashboard {...nav}/>:page==='model'?<Guide {...nav}/>:
       page==='assessment'?<Survey {...{draft,setDraft,sampleMode,setSampleMode,pending,error,setError,submit}}/>:
       page==='results'?<Results key={result?.revision} result={result}/>:<section><h1>Page not found</h1><a href="#dashboard">Return to dashboard</a></section>}
    </main>
    <footer className="wrap">Pump Watch AI <span>Academic demonstration · Tanzania</span></footer>
  </>
}
