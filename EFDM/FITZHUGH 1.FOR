                  PROGRAM FITZHUGH 1
C *******************************************************	      
C      NUMERICAL SOLUTION OF KORTEWEG de WRIES EQUATION       	    
C      ****** RAMOS, 2021 (TEST PROBLEM 5) ******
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
C >>>>>>>>>> TEST PROBLEM 5 <<<<<<<<<<<<<<<
 	WMI=0.75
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
      WW01=X(I)/(2.*SQRT(2.))
      U(I,1)=0.5+0.5*TANH(WW01)
C	WRITE(*,*) U(I,1)
  752 CONTINUE  
C ********************************************
      DO 801 J=1,NT
      DO 891 I=1,NX
C      write (*,*) I,J,NX,NT
C _____EXACT SOLUTION _________________
      VV01=(2.*WMI-1.)/SQRT(2.)
	VV02=1./(2.*SQRT(2.))
	VV03=VV02*(X(I)-VV01*T(J))
	VV04=TANH(VV03)
C	WRITE(*,*)VV04
      UEX(I,J)=0.5+0.5*VV04 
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
      WW01=(2.*WMI-1.)/SQRT(2.)
	WW02=1./(2.*SQRT(2.))
	WW03=WW02*(-10.-WW01*T(J))
	WW04=TANH(WW03)
      U(1,J)=0.5+0.5*WW04 
	ELSE 
	ENDIF
C ____ BOUNDARY CONDITION AT x=10 ___
	IF(J.GT.1) THEN
      ZZ01=(2.*WMI-1.)/SQRT(2.)
	ZZ02=1./(2.*SQRT(2.))
	ZZ03=ZZ02*(10.-ZZ01*T(J))
	ZZ04=TANH(ZZ03)
      U(NX,J)=0.5+0.5*ZZ04 
	ELSE 
	ENDIF
C **** u(x,t) DISTRIBUTION IN THE NEXT "t"-STEP ****
C ___ _____COEFFICENTS IN THE DIFFERENCE EQUATION ____
      T01=AK/AH**2
	T02=1.-2.*T01-WMI*AK
	T03=1.+WMI
      T04=U(I,J)**2
	T05=U(I,J)**3
C __________________________    
      U(I,J+1)=U(I-1,J)*T01+U(I,J)*T02-T05*AK+T04*AK*T03+U(I+1,J)*T01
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