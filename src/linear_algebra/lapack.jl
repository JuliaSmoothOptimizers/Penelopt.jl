for (getrf, getrs, T) in ((:sgetrf_, :sgetrs_, :Float32), (:dgetrf_, :dgetrs_, :Float64))
  @eval begin

    function getrf!(
      m::BlasInt,
      n::BlasInt,
      a::AbstractMatrix{$T},
      lda::BlasInt,
      ipiv::AbstractVector{BlasInt},
      info::Base.RefValue{BlasInt},
    )
      ccall(
        (@blasfunc($getrf), libblastrampoline),
        Cvoid,
        (Ref{BlasInt}, Ref{BlasInt}, Ptr{$T}, Ref{BlasInt}, Ptr{BlasInt}, Ref{BlasInt}),
        m,
        n,
        a,
        lda,
        ipiv,
        info,
      )
      return info[]
    end

    function getrs!(
      trans::Char,
      n::BlasInt,
      nrhs::BlasInt,
      a::AbstractMatrix{$T},
      lda::BlasInt,
      ipiv::AbstractVector{BlasInt},
      b::AbstractVecOrMat{$T},
      ldb::BlasInt,
      info::Base.RefValue{BlasInt},
    )
      ccall(
        (@blasfunc($getrs), libblastrampoline),
        Cvoid,
        (
          Ref{UInt8},
          Ref{BlasInt},
          Ref{BlasInt},
          Ptr{$T},
          Ref{BlasInt},
          Ptr{BlasInt},
          Ptr{$T},
          Ref{BlasInt},
          Ref{BlasInt},
          Clong,
        ),
        trans,
        n,
        nrhs,
        a,
        lda,
        ipiv,
        b,
        ldb,
        info,
        1,
      )
      return info[]
    end
  end
end

for (sytrf, sytrs, T) in ((:ssytrf_, :ssytrs_, :Float32), (:dsytrf_, :dsytrs_, :Float64))
  @eval begin

    function sytrf!(
      uplo::Char,
      n::BlasInt,
      a::AbstractMatrix{$T},
      lda::BlasInt,
      ipiv::AbstractVector{BlasInt},
      work::AbstractVector{$T},
      lwork::BlasInt,
      info::Base.RefValue{BlasInt},
    )
      ccall(
        (@blasfunc($sytrf), libblastrampoline),
        Cvoid,
        (
          Ref{UInt8},
          Ref{BlasInt},
          Ptr{$T},
          Ref{BlasInt},
          Ptr{BlasInt},
          Ptr{$T},
          Ref{BlasInt},
          Ref{BlasInt},
          Clong,
        ),
        uplo,
        n,
        a,
        lda,
        ipiv,
        work,
        lwork,
        info,
        1,
      )
      return info[]
    end

    function sytrs!(
      uplo::Char,
      n::BlasInt,
      nrhs::BlasInt,
      a::AbstractMatrix{$T},
      lda::BlasInt,
      ipiv::AbstractVector{BlasInt},
      b::AbstractVecOrMat{$T},
      ldb::BlasInt,
      info::Base.RefValue{BlasInt},
    )
      ccall(
        (@blasfunc($sytrs), libblastrampoline),
        Cvoid,
        (
          Ref{UInt8},
          Ref{BlasInt},
          Ref{BlasInt},
          Ptr{$T},
          Ref{BlasInt},
          Ptr{BlasInt},
          Ptr{$T},
          Ref{BlasInt},
          Ref{BlasInt},
          Clong,
        ),
        uplo,
        n,
        nrhs,
        a,
        lda,
        ipiv,
        b,
        ldb,
        info,
        1,
      )
      return info[]
    end
  end
end
