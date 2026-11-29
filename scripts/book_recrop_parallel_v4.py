"""Final staff crops: direct ROI warp, full horizontal music extent, no black scan border."""
import json,math
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
from PIL import Image
import book_pipeline_v4 as p

def pagecrop(page):
 cv2.setNumThreads(1);rr=page['records']
 if not rr:return page
 with Image.open('/home/charbelmanih/Documents/Dataset/'+rr[0]['source_file']) as im:original=im.convert('L').crop(rr[0]['page_box'])
 array=np.asarray(original);w,h=original.size
 for j,r in enumerate(rr):
  g=r['staff_lines'];s=r['staff_spacing'];center=np.mean(g);top=g[0]-4*s;bottom=g[-1]+4*s
  if j:top=max(top,(np.mean(rr[j-1]['staff_lines'])+center)/2)
  if j+1<len(rr):bottom=min(bottom,(center+np.mean(rr[j+1]['staff_lines']))/2)
  box=[round(w*.01),max(0,math.floor(top)),round(w*.98),min(h,math.ceil(bottom))];assert box[3]>box[1]
  matrix=cv2.getRotationMatrix2D((w/2,h/2),r['deskew_degrees'],1.);matrix[:,2]-=[box[0],box[1]];pixels=cv2.warpAffine(array,matrix,(box[2]-box[0],box[3]-box[1]),flags=cv2.INTER_LINEAR,borderValue=255)
  column=(pixels<80).mean(0);left=np.where(column[:round(len(column)*.15)]>.72)[0];right=np.where(column[round(len(column)*.85):]>.72)[0]+round(len(column)*.85)
  x0=int(left[-1])+8 if len(left) else 0;x1=int(right[0])-8 if len(right) else pixels.shape[1];assert x1-x0>pixels.shape[1]*.65
  pixels=pixels[:,x0:x1];box[0]+=x0;box[2]=box[0]+pixels.shape[1];folder=p.OUT/'source_drafts'/r['id'];Image.fromarray(pixels).save(folder/'source.png');r.update(staff_box=box,source_image_sha256=p.sha(folder/'source.png'),crop_revision='final_roi_warp_full_extent_black_border_trim');p.save(folder/'source.json',r)
 p.save(p.OUT/'page_geometry'/(page['page_id']+'.json'),page);return page

def main():
 m=json.loads((p.OUT/'geometry_manifest.json').read_text());pages=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for page in pool.map(pagecrop,m['pages']):pages.append(page);print(page['page_id'],page['staff_count'],flush=True)
 m['pages']=pages;m['records']=[r for page in pages for r in page['records']];m['total_staffs']=len(m['records']);p.save(p.OUT/'geometry_manifest.json',m);print('FINAL',m['total_staffs'],flush=True)
if __name__=='__main__':main()
