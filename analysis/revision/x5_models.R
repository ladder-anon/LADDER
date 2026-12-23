suppressPackageStartupMessages({
  library(data.table)
  library(clubSandwich)
  library(lme4)
  library(lmerTest)
})
options(contrasts=c("contr.sum", "contr.poly"))
root <- normalizePath(".", mustWork=TRUE)
out <- file.path(root,"reproduction/X5")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
write_table <- function(data,name) fwrite(data,file.path(out,name))
scores <- fread(file.path(root,"metrics/reconstruction_metrics.csv"))
setnames(scores,c("image_id","encoder_name","decoder_name","prompt_level"),c("Image","Describer","Generator","Level"))
setorder(scores,Image,Describer,Generator,Level)
stopifnot(nrow(scores)==32000,uniqueN(scores$Image)==500L,
          nrow(unique(scores,by=c("Image","Describer","Generator","Level")))==32000L,
          all(scores[,.N,by=Image]$N==64))
scores[,c("Image","Describer","Generator","Level"):=lapply(.SD,factor),
       .SDcols=c("Image","Describer","Generator","Level")]
scores[,lev:=as.integer(Level)]
scores[,':='(Request=interaction(Image,Describer,drop=TRUE),
             Text=interaction(Image,Describer,Level,drop=TRUE),
             Trajectory=interaction(Image,Describer,Generator,drop=TRUE))]
metrics <- c(CLIP="clip_I_G_global",DINOv2="dino_I_G_global","LPIPS-Q"="lpips_I_G_global_quality")
set.seed(20260724)
draws <- replicate(2000L,sample.int(500L,500L,replace=TRUE))
stopifnot(nrow(draws)==500L)
interval <- function(samples) unname(quantile(samples,c(.025,.975),na.rm=FALSE))

joint_tests <- function(model,assignments,terms,cluster) {
  covariance <- vcovCR(model,cluster=cluster,type="CR2")
  stopifnot(all(is.finite(covariance)))
  rbindlist(lapply(seq_along(terms),function(i) {
    columns <- which(assignments==i)
    C <- diag(length(coef(model)))[columns,,drop=FALSE]
    rank <- qr(C)$rank
    cov_rank <- qr(C %*% covariance %*% t(C))$rank
    diagnostic <- kappa(C %*% covariance %*% t(C),exact=TRUE)
    test <- tryCatch(as.data.table(Wald_test(model,constraints=C,vcov=covariance,test="HTZ")),
                     error=function(e) data.table(Fstat=NA_real_,df_num=NA_real_,df_denom=NA_real_,
                                                  p_val=NA_real_,error=conditionMessage(e)))
    cbind(data.table(term=terms[i],contrast_rank=rank,contrast_cov_rank=cov_rank,
                     contrast_cov_condition=diagnostic,clusters=nlevels(cluster)),test)
  }),fill=TRUE)
}

slope_refit <- function(y,q,r,q_fixed,within_df) {
  projected <- y %*% q
  location <- colMeans(projected)
  centered <- sweep(projected,2,location)
  source_df <- nrow(y)-1L
  covariance <- crossprod(centered)/source_df
  decomp <- eigen(covariance,symmetric=TRUE)
  perp <- y-projected %*% t(q)
  fixed_location <- as.numeric(colMeans(perp)%*%q_fixed)
  within_ss <- sum(perp^2) - nrow(y)*sum(fixed_location^2)
  sigma2 <- within_ss/within_df
  for (e in sort(decomp$values)) {
    if (e >= sigma2) break
    within_ss <- within_ss + source_df*e
    within_df <- within_df + source_df
    sigma2 <- within_ss/within_df
  }
  components <- pmax(decomp$values-sigma2,0)
  latent <- decomp$vectors %*% (components*t(decomp$vectors))
  inv_r <- solve(r)
  re <- inv_r %*% latent %*% t(inv_r)
  beta <- as.numeric(inv_r%*%location)[2]
  sd <- sqrt(max(re[2,2],0))
  c(mean=beta,sd=sd,nonpositive=if (sd>0) pnorm(-beta/sd) else as.numeric(beta<=0),
    boundary=as.numeric(any(components==0)))
}

selected <- commandArgs(trailingOnly=TRUE)
if (!length(selected)) selected <- names(metrics)
stopifnot(all(selected %in% names(metrics)))
for (metric in selected) {
  cat(metric,": CR2 and effect sizes\n")
  scores[,Score:=get(metrics[[metric]])]
  stopifnot(all(is.finite(scores$Score)))
  fit <- lm(Score~Level*Describer*Generator,data=scores)
  main_file <- paste0("cr2_factorial_",metric,".csv")
  {
    main <- joint_tests(fit,attr(model.matrix(fit),"assign"),attr(terms(fit),"term.labels"),scores$Image)
    main[,holm_interactions:=NA_real_]
    main[grepl(":",term,fixed=TRUE),holm_interactions:=p.adjust(p_val,method="holm")]
    write_table(main,main_file)
  }

  wide_gain <- dcast(scores[Level %in% c("L1","L4")],Image+Describer+Generator~Level,value.var="Score")
  wide_gain[,Gain:=L4-L1]
  gain <- lm(Gain~Describer*Generator,data=wide_gain)
  gain_tests <- joint_tests(gain,attr(model.matrix(gain),"assign"),attr(terms(gain),"term.labels"),wide_gain$Image)
  write_table(gain_tests,paste0("cr2_gain_",metric,".csv"))
  gain_within <- copy(wide_gain)
  gain_within[,Centered:=Gain-mean(Gain),by=Image]
  g2 <- lm(Centered~Describer*Generator,data=gain_within)
  ss <- anova(g2)[["Sum Sq"]]
  residual_df <- df.residual(g2)-499L
  eta <- data.table(term=rownames(anova(g2))[1:3],term_ss=ss[1:3],residual_ss=ss[4],
                    residual_df=residual_df,partial_eta2=ss[1:3]/(ss[1:3]+ss[4]))
  write_table(eta,paste0("gain_partial_eta2_",metric,".csv"))

  marginal <- scores[,.(Score=mean(Score)),by=.(Image,Level)]
  marg <- dcast(marginal,Image~Level,value.var="Score")
  m <- as.matrix(marg[,.(L1,L2,L3,L4)])
  contrasts <- cbind(m,m[,4]-m[,1],m[,2]-m[,1],m[,3]-m[,2],m[,4]-m[,3])
  colnames(contrasts)[5:8] <- c("L4_minus_L1","L2_minus_L1","L3_minus_L2","L4_minus_L3")
  points <- rbindlist(lapply(seq_len(ncol(contrasts)),function(j) {
    values <- contrasts[,j]
    ci <- interval(colMeans(matrix(values[draws],500L,2000L)))
    data.table(contrast=colnames(contrasts)[j],estimate=mean(values),low=ci[1],high=ci[2])
  }))
  pairs <- split(wide_gain,list(wide_gain$Describer,wide_gain$Generator),drop=TRUE)
  for (name in names(pairs)) {
    sub <- pairs[[name]][order(Image)]
    stopifnot(identical(as.character(sub$Image),as.character(marg$Image)))
    ci <- interval(colMeans(matrix(sub$Gain[draws],500L,2000L)))
    points <- rbind(points,data.table(contrast=paste0("L4_minus_L1:",name),estimate=mean(sub$Gain),low=ci[1],high=ci[2]))
  }
  write_table(points,paste0("effect_intervals_",metric,".csv"))

  cat(metric,": balanced random slope REML and 2,000 refits\n")
  y <- matrix(scores$Score,nrow=500L,byrow=TRUE)
  z <- cbind(1,scores$lev[1:64])
  stopifnot(all(scores$lev==rep(z[,2],500L)))
  decomp <- qr(z)
  q <- qr.Q(decomp)
  r <- qr.R(decomp)
  within_df <- 500L*(64L-2L)-(32L-2L)
  x <- model.matrix(~lev*Describer*Generator,data=scores[1:64])
  x_perp <- x-q%*%crossprod(q,x)
  sv_fixed <- svd(x_perp)
  stopifnot(sum(sv_fixed$d>1e-7)==30L)
  q_fixed <- sv_fixed$u[,seq_len(30L),drop=FALSE]
  estimate <- slope_refit(y,q,r,q_fixed,within_df)
  numeric_slope <- as.numeric(m%*%c(-.3,-.1,.1,.3))
  boot_model <- apply(draws,2,function(i) slope_refit(y[i,,drop=FALSE],q,r,q_fixed,within_df))
  stopifnot(all(is.finite(boot_model)))
  slope_lmer <- lme4::lmer(Score~lev*Describer*Generator+(1+lev|Image),data=scores,REML=TRUE,
                          control=lmerControl(optimizer="bobyqa"))
  reference <- c(mean=unname(fixef(slope_lmer)["lev"]),sd=sqrt(VarCorr(slope_lmer)$Image["lev","lev"]))
  print(rbind(exact_balanced_REML=estimate[1:2],lmer_reference=reference))
  stopifnot(max(abs(estimate[1:2]-reference))<1e-5)
  sample_boot <- colMeans(matrix((numeric_slope<=0)[draws],500L,2000L))
  rows <- rbindlist(lapply(c("mean","sd","nonpositive"),function(k) {
    ci <- interval(boot_model[k,])
    data.table(quantity=paste0("model_",k),estimate=estimate[[k]],low=ci[1],high=ci[2],
               observed_count=NA_integer_,bootstrap_failures=0L,boundary_fits=sum(boot_model["boundary",]))
  }))
  ci <- interval(sample_boot)
  rows <- rbind(rows,data.table(quantity="sample_OLS_nonpositive",estimate=mean(numeric_slope<=0),
                low=ci[1],high=ci[2],observed_count=sum(numeric_slope<=0),bootstrap_failures=0L,boundary_fits=NA_integer_))
  write_table(rows,paste0("slope_inference_",metric,".csv"))
  write_table(data.table(image_id=marg$Image,slope=numeric_slope),paste0("source_ols_slopes_",metric,".csv"))
  cat(metric,": mixed models M0 to M3\n")
  parts <- c("(1|Image)","(1|Request)","(1|Text)","(1|Trajectory)")
  diagnostics <- list()
  for (j in seq_along(parts)) {
    name <- paste0("M",j-1L)
    warnings <- character()
    frm <- as.formula(paste("Score~Level*Describer*Generator+",paste(parts[seq_len(j)],collapse="+")))
    mod <- tryCatch(withCallingHandlers(lmerTest::lmer(frm,data=scores,REML=TRUE,
                      control=lmerControl(optimizer="bobyqa")),warning=function(w) {
                        warnings <<- c(warnings,conditionMessage(w)); invokeRestart("muffleWarning")
                      }),error=function(e)e)
    if (inherits(mod,"error")) {
      diagnostics[[j]] <- data.table(model=name,formula=paste(deparse(frm),collapse=" "),status="error",
                                     warning=conditionMessage(mod))
      next
    }
    msgs <- mod@optinfo$conv$lme4$messages
    diagnostics[[j]] <- data.table(model=name,formula=paste(deparse(frm),collapse=" "),status="fit",
                                  converged=is.null(msgs)||all(grepl("boundary",msgs)),singular=isSingular(mod),
                                  residual_variance=sigma(mod)^2,warning=paste(c(warnings,msgs),collapse="; "))
    write_table(as.data.table(as.data.frame(VarCorr(mod))),paste0("variance_",metric,"_",name,".csv"))
    write_table(as.data.table(as.data.frame(coef(summary(mod))),keep.rownames="term"),
                paste0("fixed_",metric,"_",name,".csv"))
    sata <- tryCatch(as.data.table(as.data.frame(anova(mod,ddf="Satterthwaite")),keep.rownames="term"),
                     error=function(e)data.table(error=conditionMessage(e)))
    write_table(sata,paste0("satterthwaite_",metric,"_",name,".csv"))
  }
  write_table(rbindlist(diagnostics,fill=TRUE),paste0("lmm_diagnostics_",metric,".csv"))

}
