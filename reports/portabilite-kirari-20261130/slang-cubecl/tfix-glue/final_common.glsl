#include "blocks_common.glsl"
layout(std430,binding=3) readonly buffer RGB {uint v[];} rgb;
layout(std430,binding=4) buffer Full {uint v[];} full_cell;
// S[30..40] : w,h,conf_in,mask_half,conf_out,net_out,external_out,total,rgb_stride,conf_ld,conf_out_ld.
uint nw(){return s.v[30];} uint nh(){return s.v[31];}
uint net_plane(){return nw()*nh();} uint lp(){return width(2u)*height(2u);}
bool half_mode(){return s.v[27]!=0u;}
float image(uint r,uint c,uint p){
    if(half_mode()){
        uint i=r*s.v[0]+c*net_plane()+p;
        return unpackHalf2x16(packs.v[i/2u])[i%2u];
    }
    uint i=r*s.v[38]+c*net_plane()+p;
    return unpackHalf2x16(rgb.v[i/2u])[i%2u];
}
float round_half(float v){return unpackHalf2x16(hcode(v)).x;}
float last_at(uint k,uint c,uint x,uint y){
    uint lw=width(2u),lh=height(2u),yw=s.v[18],yh=s.v[21],yp=yw*yh;
    Axis ax=axis(x,yw,lw),ay=axis(y,yh,lh);
    float a=zone_read(address(yoff(2u),yld(),yp,k,c,uint(ay.a)*yw+uint(ax.a)));
    float b=zone_read(address(yoff(2u),yld(),yp,k,c,uint(ay.a)*yw+uint(ax.b)));
    float d=zone_read(address(yoff(2u),yld(),yp,k,c,uint(ay.b)*yw+uint(ax.a)));
    float e=zone_read(address(yoff(2u),yld(),yp,k,c,uint(ay.b)*yw+uint(ax.b)));
    precise float z=lerp2(a,b,d,e,ax,ay);
    if(c<2u)z=z+zone_read(address(xoff(2u),xld(2u),lw*lh,k,24u+c,y*lw+x));return z;
}
float last_full(uint k,uint c,uint x,uint y){
    Axis ax=axis(x,width(2u),nw()),ay=axis(y,height(2u),nh());
    return lerp2(last_at(k,c,uint(ax.a),uint(ay.a)),last_at(k,c,uint(ax.b),uint(ay.a)),
                 last_at(k,c,uint(ax.a),uint(ay.b)),last_at(k,c,uint(ax.b),uint(ay.b)),ax,ay);
}
struct Tap{ivec4 pos;vec4 weights;float valid;};
Tap zero_tap(float ux,float uy,uint w,uint h){
    precise float px=isnan(ux)?-2.0:clamp(ux,-2.0,float(w)+1.0);
    precise float py=isnan(uy)?-2.0:clamp(uy,-2.0,float(h)+1.0);
    int bx=int(floor(px)),by=int(floor(py));
    precise float wx=px-float(bx),wy=py-float(by),valid=0.0;Tap t;
    for(uint i=0u;i<4u;++i){
        int x=bx+int(i&1u),y=by+int(i>>1u);
        bool inside=x>=0&&y>=0&&x<int(w)&&y<int(h);
        precise float weight=((i&1u)!=0u?wx:1.0-wx)*((i>>1u)!=0u?wy:1.0-wy);
        t.pos[i]=inside?y*int(w)+x:0;t.weights[i]=inside?weight:0.0;valid=valid+t.weights[i];
    }
    t.valid=valid;return t;
}
float warp_rgb(uint r,uint c,Tap t){precise float z=0.0;for(uint i=0;i<4u;++i)z=z+t.weights[i]*image(r,c,uint(t.pos[i]));return z;}
float warp_traits(uint r,uint c,Tap t){precise float z=0.0;for(uint i=0;i<4u;++i)z=z+t.weights[i]*pack_read(r,2u,c+3u,uint(t.pos[i]));return z;}
float sigmoid(float x){return 1.0/(1.0+exp(-x));}
