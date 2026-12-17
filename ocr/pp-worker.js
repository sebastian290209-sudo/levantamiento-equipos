importScripts("pp.js");
onmessage=async e=>{const {id,bitmap,long,cmd}=e.data;
 const prog=t=>postMessage({id,prog:t});
 try{if(cmd==="load"){await PP.load(prog);postMessage({id,done:true});return}
  const lines=await PP.run(bitmap,{long,prog});if(bitmap.close)bitmap.close();
  const rows=PP.rows(lines);postMessage({id,done:true,lines,rows:rows.map(r=>({text:r.text,conf:r.conf})),rot:lines.rot||0})}
 catch(err){postMessage({id,error:String((err&&err.message)||err)})}};
