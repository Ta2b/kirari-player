// Contrat tfix_fused.h : sept packed CHW contigus pour le banc, zone fenêtre offset en FP16.
layout(local_size_x=128) in;
layout(std430,binding=0) readonly buffer Pack0 {uint v[];} pack0;
layout(std430,binding=1) readonly buffer Pack1 {uint v[];} pack1;
layout(std430,binding=2) readonly buffer Pack2 {uint v[];} pack2;
layout(std430,binding=3) readonly buffer Pack3 {uint v[];} pack3;
layout(std430,binding=4) readonly buffer Pack4 {uint v[];} pack4;
layout(std430,binding=5) readonly buffer Pack5 {uint v[];} pack5;
layout(std430,binding=6) readonly buffer Pack6 {uint v[];} pack6;
layout(std430,binding=7) buffer Zone {uint v[];} zone;
layout(std430,binding=8) readonly buffer Shape {uint v[];} s;
uint pack_word(uint r,uint i){switch(r){case 0u:return pack0.v[i];case 1u:return pack1.v[i];case 2u:return pack2.v[i];case 3u:return pack3.v[i];case 4u:return pack4.v[i];case 5u:return pack5.v[i];default:return pack6.v[i];}}
// S : packed_stride, pyramid[3], x[3], y[3], lw[3], lh[3], yw[3], yh[3], xld[3], yld, native, half, level, zone_size.
uint linear_id(){return gl_GlobalInvocationID.x+gl_GlobalInvocationID.y*gl_NumWorkGroups.x*gl_WorkGroupSize.x;}
uint level() {return s.v[28];}
uint width(uint l){return s.v[10u+l];} uint height(uint l){return s.v[13u+l];}
uint xoff(uint l){return s.v[4u+l];} uint yoff(uint l){return s.v[7u+l];}
uint xld(uint l){return s.v[22u+l];} uint yld(){return s.v[25];}
bool native(){return s.v[26]!=0u;}
const uint frames[6]=uint[6](0u,1u,2u,4u,5u,6u);
const float times[6]=float[6](-1.0,-0.66650390625,-0.333251953125,0.333251953125,0.66650390625,1.0);
float zone_read(uint i){return unpackHalf2x16(zone.v[i/2u])[i%2u];}
uint pcode(uint r,uint l,uint c,uint p) {
    uint i=s.v[1u+l]+c*(width(l)*height(l))+p;
    return (pack_word(r,i/2u)>>(16u*(i%2u)))&0xffffu;
}
float pack_read(uint r,uint l,uint c,uint p){return unpackHalf2x16(pcode(r,l,c,p)).x;}
uint address(uint off,uint ld,uint plane,uint k,uint c,uint p){
    return off+k*ld*plane+(native()?p*ld+c:c*plane+p);
}
uvec3 coords(uint i,uint plane,uint ld) {
    uint k=i/(ld*plane),a=i%(ld*plane);
    return native()?uvec3(k,a%ld,a/ld):uvec3(k,a/plane,a%plane);
}
uint hcode(float x){return packHalf2x16(vec2(x,0.0))&0xffffu;}
// Resize : même formule/poids que net_resize.comp, ici ratio d'entrée/sortie comme tfix::resize_axis.
struct Axis {int a,b;float w;};
Axis axis(uint p,uint ni,uint no){
    precise float ratio=float(ni)/float(no);
    precise float q=clamp((float(p)+0.5)*ratio-0.5,0.0,float(ni-1u));
    int a=int(q);return Axis(a,min(a+1,int(ni)-1),q-float(a));
}
float lerp2(float a,float b,float c,float d,Axis x,Axis y){
    precise float top=a*(1.0-x.w)+b*x.w;
    precise float bot=c*(1.0-x.w)+d*x.w;
    precise float z=top*(1.0-y.w)+bot*y.w;return z;
}
uint concat_code(uint l,uint k,uint c,uint p){
    if(c<3u) return pcode(3u,l,c,p);
    if(c<6u) return pcode(frames[k],l,c-3u,p);
    if(c<10u) return pcode(3u,l,c-3u,p);
    if(c<14u) return pcode(frames[k],l,c-7u,p);
    if(c==14u) return hcode(times[k]);
    return 0u;
}
