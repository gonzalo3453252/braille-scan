package pe.unmsm.braillescan.ensayoexterno;
import android.app.*;
import android.content.*;
import android.os.*;
import android.util.Log;
import android.util.Base64;
import java.io.*;
import java.lang.reflect.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.*;
import java.util.concurrent.*;
import java.util.zip.*;
import org.json.*;

public final class Test19 extends Instrumentation {
  int jobs, from, until;
  Object reader;
  Method call;
  String arms;
  @Override public void onCreate(Bundle args) {
    super.onCreate(args);
    jobs=Integer.parseInt(args.getString("jobs","2"));
    from=Integer.parseInt(args.getString("from","0"));
    until=Integer.parseInt(args.getString("until","50"));
    arms=args.getString("arms","all,42,123,2026");
    start();
  }
  void report(String key,String value) {
    Bundle b=new Bundle();
    b.putString(key,value);
    sendStatus(1,b);
  }
  static byte[] contents(InputStream in) throws IOException {
    ByteArrayOutputStream out=new ByteArrayOutputStream();
    byte[] buf=new byte[65536]; int n;
    while((n=in.read(buf))>=0) out.write(buf,0,n);
    return out.toByteArray();
  }
  void init(File dir) throws Exception {
    Context c=getTargetContext();
    String ver=c.getPackageManager().getPackageInfo(c.getPackageName(),0).versionName;
    if (!"1.9.1-lab".equals(ver)) throw new IOException("Wrong version "+ver);
    Class<?> engine=c.getClassLoader().loadClass("pe.unmsm.braillescan.NativeOcr");
    reader=engine.getConstructor(Context.class,int.class).newInstance(c,2);
    call=engine.getMethod("request",String.class,File.class);
    report("config",ver+" "+arms+" jobs="+jobs);
  }
  String runOne(File input) throws Exception {
    String h=input.getName().split("\\.")[0];
    byte[] sum=MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(input.toPath()));
    StringBuilder digest=new StringBuilder();
    for(byte v:sum)digest.append(String.format(Locale.ROOT,"%02x", v&255));
    if(!h.contentEquals(digest))throw new IOException("Digest");
    report("start",h);
    android.graphics.BitmapFactory.Options opt=new android.graphics.BitmapFactory.Options();
    opt.inJustDecodeBounds=true;
    android.graphics.BitmapFactory.decodeFile(input.getAbsolutePath(),opt);
    String selected=(opt.outWidth==640 && opt.outHeight==640)?"celda":"banco_escaneo";
    String res=call.invoke(reader,selected,input).toString();
    if(!new JSONObject(res).getString("sha256").equals(h))throw new IOException("Photo");
    return Base64.encodeToString(res.getBytes(StandardCharsets.UTF_8),Base64.NO_WRAP);
  }
  @Override public void onStart() {
    File dir=null; ExecutorService pool=null;
    try{
      dir=Files.createTempDirectory(getTargetContext().getCacheDir().toPath(),"ensayo19-").toFile();
      List<File> photos=new ArrayList<>();
      File source=new File(getTargetContext().getExternalFilesDir(null),"externa191.zip");
      try(ZipInputStream z=new ZipInputStream(new BufferedInputStream(new FileInputStream(source),262144))){
        for(ZipEntry e; (e=z.getNextEntry())!=null;){
          if(!e.getName().matches("real_[0-9a-f]{64}\\.[a-zA-Z0-9]+"))continue;
          File file=new File(dir,e.getName().substring(5));
          Files.write(file.toPath(), contents(z));
          photos.add(file);
        }
      }
      photos.sort(Comparator.comparing(File::getName));
      if(photos.size()<until||new HashSet<>(photos).size()!=photos.size())throw new IOException("Manifest");
      init(dir);
      pool=Executors.newFixedThreadPool(jobs,r->new Thread(null,r,"BrailleScan test",32L*1024*1024));
      ExecutorCompletionService<String> ecs=new ExecutorCompletionService<>(pool);
      for(File file:photos.subList(from,until))ecs.submit(()->runOne(file));
      for(int i=from;i<until;i++)report("row",ecs.take().get());
      Bundle b=new Bundle(); b.putInt("n",until-from);
      finish(Activity.RESULT_OK,b);
    } catch(Throwable e) {
      Bundle b=new Bundle();
      b.putString("error",Log.getStackTraceString(e));
      finish(Activity.RESULT_CANCELED,b);
    } finally {
      if(pool!=null)pool.shutdownNow();
      if(dir!=null){File[] all=dir.listFiles(); if(all!=null)for(File f:all)f.delete(); dir.delete();}
    }
  }
}
