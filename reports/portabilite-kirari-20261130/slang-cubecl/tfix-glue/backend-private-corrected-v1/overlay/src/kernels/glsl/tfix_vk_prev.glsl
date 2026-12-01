// Même calcul FP32 du résiduel et des deux Resize que la colle d'origine.
float prev_at(uint l,uint k,uint c,uint x,uint y){
    uint lw=width(l),lh=height(l),yw=s.v[16u+l],yh=s.v[19u+l],yp=yw*yh;
    Axis ax=axis(x,yw,lw),ay=axis(y,yh,lh);
    float a=zone_read(address(yoff(l),yld(),yp,k,c,uint(ay.a)*yw+uint(ax.a)));
    float b=zone_read(address(yoff(l),yld(),yp,k,c,uint(ay.a)*yw+uint(ax.b)));
    float d=zone_read(address(yoff(l),yld(),yp,k,c,uint(ay.b)*yw+uint(ax.a)));
    float e=zone_read(address(yoff(l),yld(),yp,k,c,uint(ay.b)*yw+uint(ax.b)));
    precise float z=lerp2(a,b,d,e,ax,ay);
    if(l==1u&&c<2u) z=z+zone_read(address(xoff(1u),xld(1u),lw*lh,k,24u+c,y*lw+x));
    return z;
}
float prev(uint l,uint k,uint c,uint x,uint y){
    Axis ax=axis(x,width(l-1u),width(l)),ay=axis(y,height(l-1u),height(l));
    return lerp2(prev_at(l-1u,k,c,uint(ax.a),uint(ay.a)),prev_at(l-1u,k,c,uint(ax.b),uint(ay.a)),
                 prev_at(l-1u,k,c,uint(ax.a),uint(ay.b)),prev_at(l-1u,k,c,uint(ax.b),uint(ay.b)),ax,ay);
}
