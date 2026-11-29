\version "2.24.4"
#(set-global-staff-size 16)

#(define myDrums
  '(
    (bassdrum        default   #f           -3)
    (pedalhihat      cross     #f           -5)
    (lowfloortom     default   #f           -1)
    (snare           default   #f            1)
    (lowtom          default   #f            2)
    (hightom         default   #f            3)
    (ridecymbal      cross     #f            4)
    (closedhihat     cross     #f            5)
    (hihat           cross     #f            5)
    (openhihat       cross     open          5)
    (crashcymbal     cross     #f            6)
  ))

\header {
  title = "Drum Score"
  tagline = ##f
}

\paper {
  #(set-paper-size "a4")
  systems-per-page = #5
  ragged-last = ##f
}

handsMusic = \drummode {
  \numericTimeSignature
  \time 6/8
  \tempo 4 = 100
  \repeat percent 4 { hhc8 hhc8 hhc8 <hho sn>8 hhc8 hhc8 | }
}

feetMusic = \drummode {
  \numericTimeSignature
  \time 6/8
  \repeat percent 4 { bd8 r8 bd8 r4 bd8 | }
}

\score {
  \new DrumStaff \with {
    drumStyleTable = #(alist->hash-table myDrums)
    \override StaffSymbol.line-count = #5
  } <<
    \new DrumVoice { \voiceOne \handsMusic }
    \new DrumVoice { \voiceTwo \feetMusic }
  >>
  \layout {
    indent = 0\mm
    \context {
      \Score
      \override NonMusicalPaperColumn.line-break-permission = ##f
  \override Score.BarNumber.break-visibility = #end-of-line-invisible
    }
  }
}
