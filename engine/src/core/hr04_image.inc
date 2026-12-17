/* Single-slot, in-process only. Never deserialize from a shared file name.
 * Save the newest complete chunk boundary and require an exact token match.
 * Image KV runs on a separate anonymous inode, never over the saved text. */
#ifndef P36_NO_GPU
static struct {
    FILE *f;
    p36_session *owner;
    p36_tokens prefix;
    int fd, fw;
    uint32_t lo, hi, persisted;
    uint64_t bytes;
} hri;

static void hri_drop(void) {
    if (!hri.f) return;
    fclose(hri.f);
    if (hri.fd >= 0) close(hri.fd);
    if (hri.fw >= 0) close(hri.fw);
    p36_tokens_free(&hri.prefix);
    memset(&hri, 0, sizeof hri);
}

static bool hri_data(void *ptr, size_t n, bool load) {
    if (!ptr || !n) return false;
    hri.bytes += n;
    return load ? fread(ptr, 1, n, hri.f) == n : fwrite(ptr, 1, n, hri.f) == n;
}

static bool hri_tensor(p36_gpu_tensor *v, bool load) {
    if (!v) return false;
    uint64_t bytes = p36_gpu_tensor_bytes(v);
    if (!load) return hri_data((void *)p36_gpu_tensor_contents_named(v, "hr04_store"), bytes, false);
    /* hrt.iobuf is idle after hrt_reset; transfer at most 1 MiB at a time. */
    for (uint64_t off=0; off<bytes;) {
        uint64_t n=bytes-off < (1u<<20) ? bytes-off : (1u<<20);
        if (!hri_data(hrt.iobuf,n,true) || !p36_gpu_tensor_write(v,off,hrt.iobuf,n)) return false;
        off+=n;
    }
    return true;
}

static bool hri_state(p36_vulkan_runtime *rt, bool load) {
    for (unsigned i=0; i<hrt.n_main; i++) {
        unsigned il=hrt.il_of[i];
        hrt_layer *l=&hrt.L[i];
        if (!hri_data(l->tab,hrt.max_blocks*sizeof(uint32_t),load) ||
            !hri_data(l->slot_blk,hrt.C*sizeof(uint32_t),load) ||
            !hri_data(l->slot_stamp,hrt.C*sizeof(uint32_t),load) ||
            !hri_data(&l->n_used,sizeof l->n_used,load) ||
            !hri_data(&l->stamp,sizeof l->stamp,load) ||
            !hri_data(&l->hand,sizeof l->hand,load) ||
            !hri_tensor(rt->full[il].k,load) || !hri_tensor(rt->full[il].v,load) ||
            !hri_tensor(rt->qsa_kpool_q8[il],load) || !hri_tensor(rt->qsa_kpool_sc[il],load))
            return false;
        if (load) {
            if(l->n_used>hrt.C || l->hand>=hrt.C) return false;
            for(uint32_t b=0;b<hrt.max_blocks;b++){
                uint32_t slot=l->tab[b];
                if(slot!=HRT_NONE && (slot<hrt.R || slot-hrt.R>=l->n_used || l->slot_blk[slot-hrt.R]!=b))return false;
            }
            for(uint32_t slot=0;slot<hrt.C;slot++){
                uint32_t b=l->slot_blk[slot];
                if(b!=HRT_NONE && (b>=hrt.max_blocks || l->tab[b]!=hrt.R+slot))return false;
            }
        }
        if (load && !p36_gpu_tensor_write(l->g_tab,0,l->tab,hrt.max_blocks*sizeof(uint32_t))) return false;
    }
    return true;
}

static int hri_tmp(void) {
    const char *dir=getenv("HR_KVTIER_DIR");
    return dir && dir[0]=='/' ? open(dir,O_TMPFILE|O_RDWR|O_CLOEXEC,0600) : -1;
}

static void hri_save(p36_session *s) {
    p36_vulkan_runtime *rt=s->runtime;
    p36_hr_anchor a=g_hr_anchor[0];
    if (!a.valid || a.owner!=s || !a.buf || a.has_logits || a.pos<4096 ||
        a.pos>s->checkpoint.len || (hrt.ring_lo && (uint32_t)a.pos/4 < hrt.ring_lo+512u) ||
        !s->checkpoint_valid || s->vision_state || s->rope_delta ||
        hrt.n_main!=10 || hrt.failed || !hrt.sync_pf) return;
    double start=hrt_now_ms();
    bool mtp=rt->mtp_enabled;
    if (mtp) hrdyn04_boundary(s,s->checkpoint.len,0,s->checkpoint.len,s->checkpoint.len,true);
    if (rt->mtp_enabled || !p36_gpu_synchronize()) return;
    pthread_mutex_lock(&hrt.mu);
    while (hrt.inflight) pthread_cond_wait(&hrt.cv_done,&hrt.mu);
    pthread_mutex_unlock(&hrt.mu);
    hrt_apply(rt);
    hrt_flush_tabs();
    if (hrt.failed || !p36_gpu_synchronize()) return;
    if (!hr_rw_restore(rt,&g_hr_anchor[0])) {p36_session_invalidate(s);return;}
    int data=hri_tmp();
    if (data<0) return;
    hri.f=fdopen(data,"w+b");
    if (!hri.f) { close(data); return; }
    hri.fd=hri.fw=-1;
    const size_t need=p36_hr_anchor_walk(rt,NULL,0);
    if (!need || a.cap<need || !hri_data(a.buf,need,false) ||
        !hri_state(rt,false) || fflush(hri.f) || fseeko(hri.f,0,SEEK_SET)) {
        hri_drop();return;
    }
    int w=hri_tmp();
    if(w<0){hri_drop();return;}
    char path[64];snprintf(path,sizeof path,"/proc/self/fd/%d",w);
    int r=open(path,O_RDONLY|O_DIRECT|O_CLOEXEC);
    if(r<0){close(w);hri_drop();return;}
    hri.fd=hrt.fd;hri.fw=hrt.fd_w;
    hrt.fd=r;hrt.fd_w=w;
    hri.lo=hrt.ring_lo;hri.hi=hrt.ring_hi;hri.persisted=hrt.persist_hi;
    hri.owner=s;
    for(int i=0;i<a.pos;i++)p36_tokens_push(&hri.prefix,s->checkpoint.v[i]);
    fprintf(stderr,"HR04_IMAGE saved=%d bytes=%llu ms=%.2f\n",a.pos,(unsigned long long)hri.bytes,hrt_now_ms()-start);
    p36_session_invalidate(s);
}

static bool hri_load(p36_session *s,const p36_tokens *prompt) {
    p36_vulkan_runtime *rt=s->runtime;
    if (hri.owner!=s || !hri.f || rt->mtp_enabled || prompt->len<=hri.prefix.len ||
        !p36_tokens_starts_with(prompt,&hri.prefix)) return false;
    double start=hrt_now_ms();
    const uint64_t bytes=hri.bytes;
    hri.bytes=0;
    p36_session_invalidate(s);
    const size_t need=p36_hr_anchor_walk(rt,NULL,0);
    uint8_t *buf=need?malloc(need):NULL;
    bool ok=buf && hri_data(buf,need,true) && hri_state(rt,true) &&
        hri.bytes==bytes && p36_hr_anchor_walk(rt,buf,2)==need && p36_gpu_synchronize();
    free(buf);
    if(!ok){p36_session_invalidate(s);return false;}
    close(hrt.fd);close(hrt.fd_w);
    hrt.fd=hri.fd;hrt.fd_w=hri.fw;
    hri.fd=hri.fw=-1;
    hrt.ring_lo=hri.lo;hrt.ring_hi=hri.hi;hrt.persist_hi=hri.persisted;
    p36_tokens_copy(&s->checkpoint,&hri.prefix);
    s->checkpoint_valid=true;
    s->logits_stale=true;
    s->logits_host_valid=s->gpu_top2_valid=false;
    s->spec_tail_valid=s->copyrun_tail_valid=s->spec_tail_tops_raw=s->spec_bonus_valid=false;
    fprintf(stderr,"HR04_IMAGE restored=%d ms=%.2f\n",s->checkpoint.len,hrt_now_ms()-start);
    return true;
}
#endif
void p36_hr_image_turn(p36_session *s,const p36_tokens *prompt,bool image,bool off) {
#ifndef P36_NO_GPU
    if(!getenv("HR04_IMAGE_CACHE") || !hrdyn04_enabled() || !p36_engine_uses_vulkan_runtime(s->engine) ||
       strcmp(getenv("HR04_IMAGE_CACHE"),"1"))return;
    if(off || (hri.f && hri.owner!=s)){hri_drop();return;}
    if(image){
        if(!hri.f)hri_save(s);
    }else if(hri.f){
        if(!hri_load(s,prompt))fprintf(stderr,"HR04_IMAGE miss\n");
        hri_drop();
    }
#else
    (void)s;(void)prompt;(void)image;(void)off;
#endif
}

static void hri_release_owner(const p36_session *s) {
#ifndef P36_NO_GPU
    if(hri.owner==s)hri_drop();
#else
    (void)s;
#endif
}
