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
  \time 4/4
  \tempo 4 = 107
  <cymc hho>4 <hho sn>8 hho8 hhc8 hhc8 <hho sn>8 hhc8 |
  \repeat percent 2 { hhc8 hhc8 <hho sn>8 hhc8 hhc8 hhc8 <hho sn>8 hhc8 | }
  hhc8 hhc8 <hho sn>8 hhc8 sn16 sn16 tomh16 tomh16 toml16 toml16 tomfl16 hhc16 | \break
  r16 tomfl16 tomfl8 r4 r2 |
}

feetMusic = \drummode {
  \numericTimeSignature
  \time 4/4
  bd4 r4 bd8 bd8 r4 |
  \repeat percent 2 { bd4 r4 bd8 bd8 r4 | }
  bd4 r4 r4 r8. bd16 |
  s1 |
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
