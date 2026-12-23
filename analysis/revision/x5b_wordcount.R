suppressPackageStartupMessages({library(data.table); library(plm); library(clubSandwich)})
root <- normalizePath(".",mustWork=TRUE)
out <- file.path(root,"reproduction/X5b")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
d <- fread(file.path(root,"metrics/reconstruction_metrics.csv"))
cpt <- fread(file.path(root,"descriptions/caption_texts.csv"))
stopifnot(nrow(cpt)==8000, nrow(unique(cpt,by=c("image_id","encoder_name","prompt_level")))==8000)
fwrite(cpt[,.(n=.N,mean_words=mean(word_count)),by=.(prompt_level,encoder_name)],file.path(out,"wordcount_audit.csv"))
keys <- c("image_id","encoder_name","prompt_level")
d <- merge(d[prompt_level=="L4"],cpt[prompt_level=="L4",c(keys,"word_count"),with=FALSE],by=keys)
stopifnot(nrow(d)==8000,length(unique(d$image_id))==500,
          all(d[,.N,by=image_id]$N==16),all(d$word_count>0))
d[,Describer:=relevel(factor(encoder_name),ref=unique(encoder_name[grepl("internvl",encoder_name)]))]
d[,Generator:=factor(decoder_name)]
d[,words10:=word_count/10]
metrics <- c(CLIP="clip_I_G_global",DINOv2="dino_I_G_global","LPIPS-Q"="lpips_I_G_global_quality")
results <- list()
for (metric in names(metrics)) {
  d[,score:=get(metrics[[metric]])]
  for (spec in 1:2) {
    rhs <- if (spec==1L) "Describer+Generator" else "Describer+Generator+words10"
    m <- plm(as.formula(paste("score~",rhs)),data=as.data.frame(d),index="image_id",model="within")
    covariance <- vcovCR(m,type="CR2")
    z <- as.data.table(coef_test(m,vcov=covariance,test="Satterthwaite"),keep.rownames="name")
    if (!"Coef" %in% names(z)) z[,Coef:=name]
    z[,':='(metric=metric,model=spec,low=beta-qt(.975,df_Satt)*SE,high=beta+qt(.975,df_Satt)*SE)]
    results[[length(results)+1L]] <- z
  }
}
fwrite(rbindlist(results,fill=TRUE),file.path(out,"l4_wordcount_cr2.csv"))
writeLines(capture.output(sessionInfo()),file.path(out,"R_sessionInfo.txt"))
