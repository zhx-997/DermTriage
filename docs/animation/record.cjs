// Export the same SVG timeline at exact frame times using Chromium and FFmpeg.
const {chromium} = require('playwright')
const {spawn} = require('node:child_process')
const {once} = require('node:events')
const {pathToFileURL} = require('node:url')
const path = require('node:path')
const fs = require('node:fs')
const assert = require('node:assert/strict')

const FPS = 30
const duration = 24
const width = 1920, height = 1080
const frames = duration * FPS
const out = path.resolve(process.argv[2])
const executablePath = process.env.CHROMIUM_PATH
const ffmpeg = process.env.FFMPEG_PATH

async function record(){
  assert(executablePath && fs.existsSync(executablePath))
  assert(ffmpeg && fs.existsSync(ffmpeg))
  assert(!fs.existsSync(out), 'Select a new output filename')
  const browser = await chromium.launch({headless:true, executablePath})
  const page = await browser.newPage({viewport:{width,height},reducedMotion:'no-preference'})
  await page.goto(pathToFileURL(path.join(__dirname,'distillation.svg')).href)
  const count = await page.evaluate(async ([w,h])=>{
    const svg = document.documentElement
    svg.setAttribute('width', w)
    svg.setAttribute('height', h)
    const all = document.getAnimations()
    all.forEach(a=>a.pause())
    await Promise.all(all.map(a=>a.ready))
    return all.length
  },[width,height])
  assert(count>15)
  const encoder = spawn(ffmpeg, [
    '-hide_banner','-loglevel','error','-n','-f','image2pipe','-framerate',String(FPS),
    '-vcodec','png','-i','pipe:0','-an','-c:v','libx264','-crf','16','-preset','fast',
    '-threads','4','-vf','scale=out_color_matrix=bt709,format=yuv420p','-colorspace','bt709',
    '-color_primaries','bt709','-color_trc','bt709','-map_metadata','-1','-movflags','+faststart',out
  ], {windowsHide:true,stdio:['pipe','ignore','inherit']})
  const finished = once(encoder,'close')
  for(let i=0;i<frames;i++){
    const index = await page.evaluate(t=>{
      for (const a of document.getAnimations()) a.currentTime=t
      return Array.from(document.querySelectorAll('g[id^="scene-"]')).findIndex(
        e=>Number(getComputedStyle(e).opacity)===1)
    }, 1000*i/FPS)
    assert.equal(index, Math.floor(i/(6*FPS)))
    const png=await page.screenshot({type:'png',animations:'allow'})
    if(!encoder.stdin.write(png)) await once(encoder.stdin,'drain')
    if(i%60===0) console.log(i, '/', frames)
  }
  encoder.stdin.end()
  const [code] = await finished
  assert.equal(code,0)
  await browser.close()
  console.log('Complete:',frames,'frames')
}
record().catch(e=>{console.error(e);process.exit(1)})
