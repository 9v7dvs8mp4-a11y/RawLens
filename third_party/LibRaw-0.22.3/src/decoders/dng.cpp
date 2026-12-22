// Modified by RawLens (2026-12-22). See THIRD_PARTY.md for the changes.
/* -*- C++ -*-
 * Copyright 2019-2025 LibRaw LLC (info@libraw.org)
 *
 LibRaw uses code from dcraw.c -- Dave Coffin's raw photo decoder,
 dcraw.c is copyright 1997-2018 by Dave Coffin, dcoffin a cybercom o net.
 LibRaw do not use RESTRICTED code from dcraw.c

 LibRaw is free software; you can redistribute it and/or modify
 it under the terms of the one of two licenses as you choose:

1. GNU LESSER GENERAL PUBLIC LICENSE version 2.1
   (See file LICENSE.LGPL provided in LibRaw distribution archive for details).

2. COMMON DEVELOPMENT AND DISTRIBUTION LICENSE (CDDL) Version 1.0
   (See file LICENSE.CDDL provided in LibRaw distribution archive for details).

 */

#include <cstdlib>
#include "../../internal/dcraw_defs.h"
#undef data_error

void LibRaw::vc5_dng_load_raw_placeholder()
{
    // placeholder only, real decoding implemented in GPR SDK
    if(!dng_version)
    	throw LIBRAW_EXCEPTION_IO_EOF; // never reached
    throw LIBRAW_EXCEPTION_UNSUPPORTED_FORMAT;
}
void LibRaw::jxl_dng_load_raw_placeholder()
{
  // placeholder only, real decoding implemented in DNG SDK
  throw LIBRAW_EXCEPTION_UNSUPPORTED_FORMAT;
}

void LibRaw::adobe_copy_pixel(unsigned row, unsigned col, ushort **rp)
{
  int c;

  if (tiff_samples == 2 && shot_select)
    (*rp)++;
  if (raw_image)
  {
    if (row < raw_height && col < raw_width)
      RAW(row, col) = curve[**rp];
    *rp += tiff_samples;
  }
  else
  {
    if (row < raw_height && col < raw_width)
      FORC(int(tiff_samples))
    image[row * raw_width + col][c] = curve[(*rp)[c]];
    *rp += tiff_samples;
  }
  if (tiff_samples == 2 && shot_select)
    (*rp)--;
}
void LibRaw::lossless_dng_load_raw()
{
  unsigned trow = 0, tcol = 0, jwide, jrow, jcol, row, col, i, j;
  INT64 save;
  struct jhead jh;
  ushort *rp;

  int ss = shot_select;
  shot_select = libraw_internal_data.unpacker_data.dng_frames[LIM(ss,0,(LIBRAW_IFD_MAXCOUNT*2-1))] & 0xff;

#ifdef LIBRAW_USE_OPENMP
  // Independent lossless RGB JPEG tiles. Preserve LibRaw's predictor,
  // curve and clipping. Never share a seek position or an entropy reader.
  if(!filters && !raw_image && image && tiff_samples==3 && colors==3 &&
     tile_width>=32 && tile_width<=1024 && tile_length>=32 && tile_length<=1024 &&
     !std::getenv("RAWLENS_DNG_SERIAL")){
    const INT64 tablePos=ftell(ifp),fileBytes=ifp->size();
    const int tw=tile_width,th=tile_length,nx=(raw_width+tw-1)/tw,ny=(raw_height+th-1)/th;
    const int nt=nx*ny;
    if(nt>=8 && nt<=65536 && tablePos>=0 && tablePos+4LL*nt<=fileBytes){
      std::vector<INT64> offsets(nt+1);
      bool valid=true;
      for(int k=0;k<nt;k++){
        offsets[k]=get4();
        if(offsets[k]>=fileBytes||(k&&offsets[k]<=offsets[k-1]))valid=false;
      }
      offsets[nt]=fileBytes;
      const int cap=tw*th*10+65536;
      int failed=0;
      if(valid){
#pragma omp parallel num_threads(6) reduction(|:failed)
        {
          LibRaw *decoder=nullptr;
          std::vector<unsigned char> bytes;
          try{
            decoder=new LibRaw;
            // Do not copy idata: its XMP buffer is owned by the parent.
#pragma push_macro("dng_version")
#undef dng_version
            decoder->imgdata.idata.dng_version=imgdata.idata.dng_version;
#pragma pop_macro("dng_version")
            bytes.resize(cap);
          }catch(...){failed=1;}
#pragma omp for schedule(dynamic,4)
          for(int k=0;k<nt;k++){
            if(failed)continue;
            struct jhead head={};
            bool started=false;
            try{
              INT64 span=offsets[k+1]-offsets[k];
              int count=span>cap?cap:int(span);
              bool ok=false;
#pragma omp critical(rawlens_tile_io)
              {
                try{ok=!fseek(ifp,offsets[k],SEEK_SET)&&fread(bytes.data(),1,count,ifp)==count;}
                catch(...){ok=false;}
              }
              if(!ok){failed=1;continue;}
              LibRaw_buffer_datastream stream(bytes.data(),count);
              decoder->ifp=&stream;
              started=decoder->ljpeg_start(&head,0)!=0;
              if(!started||head.algo!=0xc3||head.sraw||head.clrs!=3||head.wide!=tw||head.high!=th||head.bits!=16)
                failed=1;
              else{
                const int x0=k%nx*tw,y0=k/nx*th;
                for(int y=0;y<th;y++){
                  ushort *src=decoder->ljpeg_row(y,&head);
                  if(y0+y>=raw_height)continue;
                  for(int x=0;x<tw&&x0+x<raw_width;x++){
                    ushort *dst=image[(y0+y)*raw_width+x0+x];
                    for(int ch=0;ch<3;ch++)dst[ch]=curve[src[x*3+ch]];
                  }
                }
                if(decoder->get_internal_data_pointer()->unpacker_data.data_error)failed=1;
              }
              decoder->ifp=nullptr;
            }catch(...){decoder->ifp=nullptr;failed=1;}
            if(started)decoder->ljpeg_end(&head);
          }
          delete decoder;
        }
        checkCancel();
        if(!failed){
          shot_select=ss;
          fseek(ifp,tablePos+4LL*nt,SEEK_SET);
          return;
        }
      }
      fseek(ifp,tablePos,SEEK_SET);
    }
  }
#endif
  while (trow < raw_height)
  {
    checkCancel();
    save = ftell(ifp);
    if (tile_length < INT_MAX)
      fseek(ifp, get4(), SEEK_SET);
    if (!ljpeg_start(&jh, 0))
      break;
    jwide = jh.wide;
    if (filters || colors == 1)
      jwide *= jh.clrs;

    if(filters && (tiff_samples == 2)) // Fuji Super CCD
        jwide /= 2;
    try
    {
      switch (jh.algo)
      {
      case 0xc1:
		if (tiff_samples > 1)
			throw LIBRAW_EXCEPTION_IO_CORRUPT;
        jh.vpred[0] = 16384;
        getbits(-1);
        for (jrow = 0; jrow + 7 < (unsigned)jh.high; jrow += 8)
        {
          checkCancel();
          for (jcol = 0; jcol + 7 < (unsigned)jh.wide; jcol += 8)
          {
            ljpeg_idct(&jh);
            rp = jh.idct;
            row = trow + jcol / tile_width + jrow * 2;
            col = tcol + jcol % tile_width;
            for (i = 0; i < 16; i += 2)
              for (j = 0; j < 8; j++)
                adobe_copy_pixel(row + i, col + j, &rp);
          }
        }
        break;
      case 0xc3:
        for (row = col = jrow = 0; jrow < (unsigned)jh.high; jrow++)
        {
          checkCancel();
          rp = ljpeg_row(jrow, &jh);
          if (tiff_samples == 1 && jh.clrs > 1 && jh.clrs * jwide == raw_width)
            for (jcol = 0; jcol < jwide * jh.clrs; jcol++)
            {
              adobe_copy_pixel(trow + row, tcol + col, &rp);
              if (++col >= tile_width || col >= raw_width)
                row += 1 + (col = 0);
            }
          else
            for (jcol = 0; jcol < jwide; jcol++)
            {
              adobe_copy_pixel(trow + row, tcol + col, &rp);
              if (++col >= tile_width || col >= raw_width)
                row += 1 + (col = 0);
            }
        }
      }
    }
    catch (...)
    {
      ljpeg_end(&jh);
      shot_select = ss;
      throw;
    }
    fseek(ifp, save + 4, SEEK_SET);
    if ((tcol += tile_width) >= raw_width)
      trow += tile_length + (tcol = 0);
    ljpeg_end(&jh);
  }
  shot_select = ss;
}

void LibRaw::packed_dng_load_raw()
{
  ushort *pixel, *rp;
  unsigned row, col;

  if (tile_length < INT_MAX)
  {
      packed_tiled_dng_load_raw();
      return;
  }

  int ss = shot_select;
  shot_select = libraw_internal_data.unpacker_data.dng_frames[LIM(ss,0,(LIBRAW_IFD_MAXCOUNT*2-1))] & 0xff;

  pixel = (ushort *)calloc(raw_width, tiff_samples * sizeof *pixel);
  try
  {
    for (row = 0; row < raw_height; row++)
    {
      checkCancel();
      if (tiff_bps == 16)
        read_shorts(pixel, raw_width * tiff_samples);
      else
      {
        getbits(-1);
        for (col = 0; col < raw_width * tiff_samples; col++)
          pixel[col] = getbits(tiff_bps);
      }
      for (rp = pixel, col = 0; col < raw_width; col++)
        adobe_copy_pixel(row, col, &rp);
    }
  }
  catch (...)
  {
    free(pixel);
    shot_select = ss;
    throw;
  }
  free(pixel);
  shot_select = ss;
}
#ifdef NO_JPEG
void LibRaw::lossy_dng_load_raw() {}
#else

static void jpegErrorExit_d(j_common_ptr /*cinfo*/)
{
  throw LIBRAW_EXCEPTION_DECODE_JPEG;
}

void LibRaw::lossy_dng_load_raw()
{
  if (!image)
    throw LIBRAW_EXCEPTION_IO_CORRUPT;
  struct jpeg_decompress_struct cinfo;

  unsigned sorder = order, ntags, opcode, deg, i, j, c;
  unsigned trow = 0, tcol = 0, row, col;
  INT64 save = data_offset - 4;
  ushort cur[4][256];
  double coeff[9], tot;

  // Initialize the whole curve table with the default gamma curve first:
  // an OpcodeList2 tag (meta_offset) carrying zero opcodes, or none of type
  // PolynomialMap(8), must not leave cur[][] uninitialized.
  gamma_curve(1 / 2.4, 12.92, 1, 255);
  FORC4 memcpy(cur[c], curve, sizeof cur[0]);

  if (meta_offset)
  {
    fseek(ifp, meta_offset, SEEK_SET);
    order = 0x4d4d;
    ntags = get4();
    while (ntags--)
    {
      opcode = get4();
      get4();
      get4();
      if (opcode != 8)
      {
        fseek(ifp, get4(), SEEK_CUR);
        continue;
      }
      fseek(ifp, 20, SEEK_CUR);
      if ((c = get4()) > 3)
        break;
      fseek(ifp, 12, SEEK_CUR);
      if ((deg = get4()) > 8)
        break;
      for (i = 0; i <= deg && i < 9; i++)
        coeff[i] = getreal(LIBRAW_EXIFTAG_TYPE_DOUBLE);
      for (i = 0; i < 256; i++)
      {
        for (tot = j = 0; j <= deg; j++)
          tot += coeff[j] * pow(i / 255.0, (int)j);
        cur[c][i] = (ushort)(tot * 0xffff);
      }
    }
    order = sorder;
  }

  struct jpeg_error_mgr pub;
  cinfo.err = jpeg_std_error(&pub);
  pub.error_exit = jpegErrorExit_d;

  std::vector<JSAMPLE> buf;

  jpeg_create_decompress(&cinfo);

  while (trow < raw_height)
  {
    fseek(ifp, save += 4, SEEK_SET);
    if (tile_length < INT_MAX)
      fseek(ifp, get4(), SEEK_SET);
    if (libraw_internal_data.internal_data.input->jpeg_src(&cinfo) == -1)
    {
      jpeg_destroy_decompress(&cinfo);
      throw LIBRAW_EXCEPTION_DECODE_JPEG;
    }
    jpeg_read_header(&cinfo, TRUE);
    jpeg_start_decompress(&cinfo);
	if (cinfo.output_components != colors)
		throw LIBRAW_EXCEPTION_DECODE_JPEG;

	if (buf.size() < cinfo.output_width * cinfo.output_components)
		buf = std::vector<JSAMPLE>(cinfo.output_width * cinfo.output_components,0);

    try
    {
      JSAMPLE *buffer_array[1];
      buffer_array[0] = buf.data();
      while (cinfo.output_scanline < cinfo.output_height &&
             (row = trow + cinfo.output_scanline) < height)
      {
        checkCancel();
        jpeg_read_scanlines(&cinfo, buffer_array, 1);
        for (col = 0; col < cinfo.output_width && tcol + col < width; col++)
        {
          FORC(colors) image[row * width + tcol + col][c] = cur[c][buf[col*colors+c]];
        }
      }
    }
    catch (...)
    {
      jpeg_destroy_decompress(&cinfo);
      throw;
    }
    jpeg_abort_decompress(&cinfo);
    if ((tcol += tile_width) >= raw_width)
      trow += tile_length + (tcol = 0);
  }
  jpeg_destroy_decompress(&cinfo);
  maximum = 0xffff;
}
#endif
