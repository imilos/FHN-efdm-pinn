                  PROGRAM FITZHUGH 2
C *******************************************************	      
C      NUMERICAL SOLUTION OF KORTEWEG de WRIES EQUATION       	    
C      ********** AKKOYUNLU(TEST PROBLEM 2) ***********
C *******************************************************
C ******** AN EXPLICIT FINITE-DIFFERENCE METHOD *********
C            FORTRAN CODE WRITTEN BY S. SAVOVIC
C *******************************************************
      DIMENSION U(201,500010),X(201),T(500010)
	DIMENSION UEX(201,500010)
C ___ OUTPUT DATA FILE FOR u(x,t)_______________      
      OPEN(13,FILE='FITZHUGH1.DAT',STATUS='UNKNOWN')
      OPEN(14,FILE='FITZHUGH2.DAT',STATUS='UNKNOWN')
	OPEN(21,FILE='FITZHUGH3.DAT',STATUS='UNKNOWN')
C ********* INPUT DATA **********************************
      WRITE (*,20)
   20 FORMAT ('  **** INPUT DATA ****')
      WRITE (*,841)
  841 FORMAT (' ','TIME T=')
      READ (*,*) TIME
C _________________________________________
C ******** INPUT PARAMETERS ************
 	WRO=0.75
C ********************************
C ____ POSITION OF THE LEFT BOUNDARY ______________ 
      XTL=-10.
C ____ POSITION OF THE RIGHT BOUNDARY ______________ 
	XTR=10.
C ______ DISCRETIZATION STEPS DELTA_x AND DELTA_t ____
      AH=0.5/1 ! FOR x-COORDINATE
      AK=0.0001/1	  ! FOR t (TIME)
C ___ DIMENSION OF THE GRID IN "x" DIRECTION 
      XT=XTR+ABS(XTL)+AH
C ___ DIMENSION OF THE GRID IN "t" DIRECTION            
      ZTOT=TIME     
C ____ NUMBER OF SEGMENTS IN "x" DIRECTION 
      NX=INT(XT/AH)
C ____ AT x=L=1 ____
      NXL=NX+1
C ____ NUMBER OF SEGMENTS IN "t" DIRECTION      
      NT=INT(ZTOT/AK)+1
C ____ x-VALUES ___________________________	
	X(1)=-10.
	DO 1090 I=2,NX
      X(I)=X(I-1)+AH	
C	WRITE(*,*)X(I)	
 1090 CONTINUE       
C ____ t-VALUES ___________________________
	T(1)=0.
	DO 1190 L=2,NT
      T(L)=T(L-1)+AK
C	WRITE(*,*)T(L)	
 1190 CONTINUE       
C __________ INITIAL CONDITION (t=0) _________   
      DO 752 I=1,NX
c     WRITE (*,*) 'SVETA'
      WW01=WRO/2.
      WW02=TANH(WRO*X(I)/2.)
      U(I,1)=WW01+WW01*WW02
C	WRITE(*,*) U(I,1)
  752 CONTINUE  
C ********************************************
      DO 801 J=1,NT
      DO 891 I=1,NX
C      write (*,*) I,J,NX,NT
C _____EXACT SOLUTION _________________
      VV01=WRO/2.
	VV02=X(I)-(3.-WRO)*SIN(T(J))
	VV03=TANH(VV01*VV02)
C	WRITE(*,*)VV04
      UEX(I,J)=VV01+VV01*VV03 
C	WRITE (*,*)VV01,VV02,VV03,VV04,UEX(I,J)
  891   CONTINUE
  801 CONTINUE  
C ***************  FUNCTION u(x,t) *****************
C **************************************************
      DO 696 J=1,NT
        DO 798 I=1,NX
C	WRITE (*,*) I,J
C ____ BOUNDARY CONDITION AT x=-10 __
	IF(J.GT.1) THEN
      WW01=WRO/2.
	WW02=WW01*(-10.-(3.-WRO)*SIN(T(J)))
      U(1,J)=WW01+WW01*TANH(WW02) 
	ELSE 
	ENDIF
C ____ BOUNDARY CONDITION AT x=10 ___
	IF(J.GT.1) THEN
      ZZ01=WRO/2.
	ZZ02=ZZ01*(10.-(3.-WRO)*SIN(T(J)))
      U(NX,J)=ZZ01+ZZ01*TANH(ZZ02) 
	ELSE 
	ENDIF
C **** u(x,t) DISTRIBUTION IN THE NEXT "t"-STEP ****
C ___ _____COEFFICENTS IN THE DIFFERENCE EQUATION ____
      T01=COS(T(J))*AK/(2.*AH)
      T02=COS(T(J))*AK/AH**2
	T03=-COS(T(J))*AK
	T04=1.+WRO
      T05=U(I,J)**2
	T06=U(I,J)**3
C __________________________    
      U(I,J+1)=U(I-1,J)*(T01+T02)+U(I,J)*(1.-2.*T02+2.*T03*WRO)+
     &2.*T03*T06-2.*T03*T05*T04+U(I+1,J)*(-T01+T02)	 
C	WRITE(*,*) X(I),U(I,J+1)
C ___________________________________________________
  798   CONTINUE     
  696 CONTINUE   
C ***************************************************
C     WRITE(*,*) T02
C ____ EXIT DATA FILE FOR u(x,t) DISTRIBUTION _______
CCC __EXIT DATA FOR 2-DIM u(x,T) DISTRIBUTION ____________
      WRITE (13,77)((X(I),(U(I,J)),I=1,(NXL-1)),J=NT,NT)
   77 FORMAT (' ',F10.3,2X,F17.6)
CCC __EXITA DATA FOR 3-DIM u(x,t) DISTRIBUTION ____________
      WRITE (21,97)((X(I),T(J),(U(I,J)),I=1,(NXL-1)),J=1,NT)
   97 FORMAT (' ',F17.6,2X,F17.6,2X,F17.6)
CCC  EXIT DATA FOR EXACT SOLUTION FOR TEST PROBLEM 3 ______
      WRITE (14,78)((X(I),(UEX(I,J)),I=1,(NXL-1)),J=NT,NT)
   78 FORMAT (' ',F10.3,2X,F17.6)    
      END