// Render the vector chapters at exact sample times, then insert the physical
// workstation shot between the training update and the RGB preprocessing step.
const {chromium} = require('playwright')
const {spawn} = require('node:child_process')
const {once} = require('node:events')
const path = require('node:path')
const fs = require('node:fs')
const assert = require('node:assert/strict')

const fps = 24
const chapters = require('./chapters.json')
const out = path.resolve(process.argv[2])
const movie = path.resolve(__dirname,'../application/workstation.mp4')
const labels = ['参照图','教师编码','特征对齐','教师分组','监督目标','学生投影','参数更新','图像预处理','独立推理','阈值评估']
const duration = chapter => chapter.states * (chapter.id === 0 ? 24 : 30)
const leadFrames = chapters.slice(0,8).reduce((n,s)=>n+duration(s),0)
const expectedFrames = chapters.reduce((n,s)=>n+duration(s),18*fps)

function metadata(file) {
  const lines = [';FFMETADATA1', 'title=基于多教师分组蒸馏的黑色素瘤图像分类']
  let start = 0
  function add(title,length) {
    lines.push('[CHAPTER]', 'TIMEBASE=1/'+fps, 'START='+start,'END='+(start+length),'title='+title)
    start += length
  }
  for (const s of chapters) {
    if (s.id === 8) add('皮肤镜工作站三维仿真',18*fps)
    add((s.id === 0 ? '' : String(s.id).padStart(2,'0')+' ')+s.title,duration(s))
  }
  assert.equal(start,expectedFrames)
  fs.writeFileSync(file,lines.join('\n')+'\n',{encoding:'utf8',flag:'wx'})
}

function writer(file) {
  const filters = [
    '[0:v]scale=out_color_matrix=bt709,format=yuv420p,setsar=1,split=2[left][right]',
    '[left]trim=end_frame='+leadFrames+',setpts=PTS-STARTPTS[training]',
    '[1:v]setsar=1,setpts=PTS-STARTPTS[workstation]',
    '[right]trim=start_frame='+leadFrames+',setpts=PTS-STARTPTS[testing]',
    '[training][workstation][testing]concat=n=3:v=1:a=0[film]'
  ]
  return spawn(process.env.FFMPEG_PATH,[
    '-hide_banner','-loglevel','error','-xerror','-n',
    '-f','image2pipe','-framerate',String(fps),'-vcodec','png','-threads','3','-i','pipe:0',
    '-threads','2','-i',movie,'-f','ffmetadata','-i',file,
    '-filter_complex',filters.join(';'),'-map','[film]','-map_metadata','2','-map_chapters','2',
    '-an','-r',String(fps),'-fps_mode','cfr','-c:v','libx264','-crf','16','-threads','5',
    '-preset','fast','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709',
    '-color_trc','bt709','-movflags','+faststart',out
  ],{windowsHide:true,stdio:['pipe','ignore','inherit']})
}

async function prepare(page, chapter) {
  const source = fs.readFileSync(path.resolve(__dirname,chapter.file),'utf8')
  await page.evaluate(async ({source,labels,chapter})=>{
    const row = document.getElementById('nav')
    row.replaceChildren()
    document.getElementById('scope').textContent = chapter.id === 0 ? '训练、推理与评估' :
        chapter.id === 1 ? '参照集构建' : chapter.id < 6 ? '仿体单图 · 教师目标复算' :
        chapter.id < 8 ? '三教师原型 · 六次参数更新' :
        chapter.id < 10 ? '仿体单图 · 学生独立推理' : '双教师消融 · 独立评估集'
    for (const [i,label] of labels.entries()){
      const item=document.createElement('div')
      item.className=(i+1===chapter.id)?'selected':'normal'
      item.textContent=String(i+1).padStart(2,'0')+'  '+label
      row.append(item)
    }
    const doc = new DOMParser().parseFromString(source,'image/svg+xml')
    if (doc.querySelector('parsererror')) throw new Error('Invalid SVG')
    const graphic = document.importNode(doc.documentElement,true)
    graphic.setAttribute('width','1920')
    graphic.setAttribute('height','906')
    document.getElementById('drawing').replaceChildren(graphic)
    await document.fonts.ready
    const running=document.getAnimations()
    if (running.length < chapter.states) throw new Error('Incomplete animation')
    running.forEach(a=>a.pause())
    await Promise.all(running.map(a=>a.ready))
  },{source,labels,chapter})
}

async function main(){
  assert(fs.existsSync(process.env.CHROMIUM_PATH) && fs.existsSync(process.env.FFMPEG_PATH))
  assert(!fs.existsSync(out),'Select a new filename')
  assert.equal(chapters.length,11)
  const meta=out+'.ffmeta'
  metadata(meta)
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH})
  const page=await browser.newPage({viewport:{width:1920,height:1080},reducedMotion:'no-preference'})
  await page.setContent('<!doctype html><meta charset="utf-8"><header><b>智慧识肤　DermTriage</b><span>多教师分组蒸馏</span><strong id="scope"></strong></header><main id="drawing"></main><footer id="nav"></footer>')
  await page.addStyleTag({content:[
    'body{margin:0;overflow:hidden;font-family:"Segoe UI","Microsoft YaHei",sans-serif;background:white}',
    'header{display:flex;align-items:center;height:86px;background:linear-gradient(95deg,#0e305f,#095cb1);color:white;padding:0 42px}',
    'header b{font-size:35px}header span{margin-left:38px;padding-left:38px;border-left:2px solid #95c5e9;font-size:31px}',
    'header strong{margin-left:auto;font-size:29px}main{width:1920px;height:906px}',
    'footer{display:grid;grid-template-columns:repeat(10,1fr);height:88px;align-items:stretch}',
    'footer div{display:flex;align-items:center;justify-content:center;white-space:pre;font-size:25px;font-weight:bold;border-right:2px solid white}',
    '.normal{background:#edf3f9;color:#435e79}.selected{background:#075bb1;color:#fff}'
  ].join('')})
  const encoder=writer(meta)
  const finish=once(encoder,'close')
  let frames=0
  for(const chapter of chapters){
    await prepare(page,chapter)
    const n=duration(chapter)
    for(let i=0;i<n;i++){
      const phase=await page.evaluate(({ms,id})=>{
        for (const a of document.getAnimations()) a.currentTime=ms
        const elements=Array.from(document.querySelectorAll(id===5?'.reading':'.state'))
        const current=elements.filter(g=>Number(getComputedStyle(g).opacity)===1)
        const states=new Set(current.map(g=>id===5?Number(g.id.split('-')[1])-1:Number(g.classList[1].slice(1))))
        if(states.size!==1) throw new Error('Non-unique active state')
        return [...states][0]
      },{ms:(i+.5)*1000*chapter.seconds/n,id:chapter.id})
      assert.equal(phase,Math.floor((i+.5)*chapter.states/n))
      const png=await page.screenshot({type:'png',animations:'allow'})
      if(!encoder.stdin.write(png)) await once(encoder.stdin,'drain')
      frames++
    }
    console.log(chapter.name,frames,'vector frames')
  }
  encoder.stdin.end()
  const [code]=await finish
  await browser.close()
  assert.equal(code,0)
  assert.equal(frames+18*fps,expectedFrames)
  console.log(expectedFrames,'frames /',expectedFrames/fps,'seconds')
}

main().catch(error=>{console.error(error.stack);process.exit(1)})
