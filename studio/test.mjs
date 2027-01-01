import {strict as assert} from 'node:assert'
import {analyse} from './analyse.ts'
const example=await analyse()
assert.equal(example.source,'example')
await assert.rejects(analyse(new File([''],'empty')))
if('tensors' in example){
 assert.equal(example.lowDiversity,32)
 assert.equal(example.blocks,256)
 const create=(end)=>{
 const h=JSON.stringify({t:{dtype:'BF16',shape:[8,16],data_offsets:[0,end]}})
 const n=Buffer.alloc(8);n.writeBigUInt64LE(BigInt(h.length))
 return new File([n,h,Buffer.alloc(256)],'a.safetensors')
 }
 assert.equal((await analyse(create(256))).lowDiversity,1)
 await assert.rejects(analyse(create(255)))
}else{
 assert.equal(example.lookup,'Possible match')
 assert.equal(example.records,2048)
 assert.equal((await analyse(undefined,'')).merkleRoot,example.merkleRoot)
 await assert.rejects(analyse(new File(['{'],'a.jsonl')))
 const report=await analyse(new File(['{"email":"private@example.org"}'],'a.jsonl'),'PRIVATE@example.org')
 assert.equal(report.lookup,'Possible match')
 assert(!JSON.stringify(report).includes('example.org'))
}
